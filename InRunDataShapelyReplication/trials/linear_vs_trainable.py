print('TITLE: Linear vs Trainable SFT Experiment:')
print('AUTHOR: GabeHj | DATE: 31-12-2026')
print('\nDESCRIPTION:')
print('This experiment uses SmolLM-135M-Instruct from HF')
print('It trains on the IHY SFT Dataset')
print('Both Shapley scores and the Shapley scores attributed to batches are calculated.')
print('Both Shapleys hooked from only linear layers and from all trainable layers are calculated')
print('True Shapley Approximations are summed to compare against the batched Shapleys')
print('\nPURPOSE: ')
print('Show how Shapleys can be calculated from fine-tuning data' )
print('Evaluate the need of nonlinear hooks')
print('Compare different ways of getting Shapley scores')
print('---------------------')

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from model.config import ModelConfig
import einops
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)

import mlflow
# The set_experiment API creates a new experiment if it doesn't exist.
mlflow.set_experiment("Linear vs Trainable SFT Experiment")

# IMPORTANT: Enable system metrics monitoring
mlflow.config.enable_system_metrics_logging()
mlflow.config.set_system_metrics_sampling_interval(10)



# GET MODEL
checkpoint = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    # for fp16 use `torch_dtype=torch.float16` instead
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", dtype=torch.bfloat16)
optimizer = torch.optim.SGD(model.parameters(), lr=ModelConfig.learning_rate)

# TOKENIZE AND MASK INPUTS
def encode(messages, tok=tokenizer):  # expects a (user, assistant) text pair
    
    Xy = tok.apply_chat_template(messages, add_special_tokens=False, add_generation_prompt=True).input_ids
    X = tok.apply_chat_template(messages[1:2], add_special_tokens=False).input_ids

    labels = [-100] * len(X) + Xy[len(X):]
    return Xy, labels

# GET BATCH AND INDICES
def get_batch_and_indices(data, size=ModelConfig.batch_size, tokenizer=tokenizer):

    ix = torch.randint(0, len(data), (size,))
    raw_input = [data[i] for i in ix]

    X_batch, y_batch = [], []

    for X,y in raw_input:
        #X,y = encode(val)
        X_batch.append(torch.tensor(X, dtype=torch.long, device=device).unsqueeze(0))
        y_batch.append(torch.tensor(y, dtype=torch.long, device=device).unsqueeze(0))

    return X_batch, y_batch, ix

# PAD BATCH
def pad_batch(X_batch, y_batch):
    # Flatten each [1, length] tensor and pad the batch.
    flat_X = [x.squeeze(0) for x in X_batch]
    flat_y = [y.squeeze(0) for y in y_batch]

    X_padded = torch.nn.utils.rnn.pad_sequence(
        flat_X,
        batch_first=True,
        padding_value=tokenizer.pad_token_id
    ).to(model.device)

    y_padded = torch.nn.utils.rnn.pad_sequence(
        flat_y,
        batch_first=True,
        padding_value=-100
    ).to(model.device)

    return X_padded, y_padded

# HOOK FUNCTIONS
def forward_hook(module, input, output):
    hook_data[current_mode][module] = {'activation': input[0].detach().float()}
def backward_hook(module, grad_input, grad_output):
    hook_data[current_mode][module]['delta'] = grad_output[0].detach().float()

def hook_linear(hook_data, hooks):

    for name, module in model.named_modules():
        # Only hook linear layers for simplicity
        if isinstance(module, torch.nn.Linear):

            hooks.append(module.register_forward_hook(forward_hook))
            hooks.append(module.register_full_backward_hook(backward_hook))
            hook_data['tr'][module] = {}
            hook_data['val'][module] = {}

    return hook_data, hooks

def hook_trainable(hook_data, hooks):
    # Iterate through all modules in the LLM
    for name, module in model.named_modules():
        # Populate list for each layer that is trainable
        trainable = [p for p in module.parameters(recurse=False) if p.requires_grad]
        
        if trainable:
            # Hook layer and store hooks
            hooks.append(module.register_forward_hook(forward_hook))
            hooks.append(module.register_full_backward_hook(backward_hook))
            # Initialize data
            hook_data['tr'][module] = {}
            hook_data['val'][module] = {}

    return hook_data, hooks
def resize_embedding_activations(model, hook_data):
    for m, module in model.named_modules():
        # Iterate over all hooks in the model
        if module in hook_data['tr']:
            # Unsqueeze last dim of 2d embedding (missing C dim)
            if len(hook_data['tr'][module]['activation'].shape) == 2:
                hook_data['tr'][module]['activation'] = hook_data['tr'][module]['activation'].unsqueeze(2)
            # Unsqueeze for validation run
            if len(hook_data['val'][module]['activation'].shape) == 2:
                hook_data['val'][module]['activation'] = hook_data['val'][module]['activation'].unsqueeze(2)
    return hook_data


# GET DATA
train_dataset=load_dataset("alignment-science/ihy-sft-dataset", split="train")
supervised_data = train_dataset[:]['messages']
tokenized_data = [encode(messages) for messages in supervised_data]

# HOOK DATA
hook_data = {'tr': {}, 'val': {}} # Hooked deltas and activations
hooks = [] # Store hooks
hook_data, hooks = hook_trainable(hook_data, hooks) # Hook each layer and register forward and backward passes

# HOOK ONLY LINEAR DATA
hook_data_linear = {'tr': {}, 'val': {}} # Hooked deltas and activations
hook_data_linear, hooks = hook_linear(hook_data_linear, hooks) # Hook each layer and register forward and backward passes

# Set node btw train and validation for hooking data
current_mode = None

# Initialize trainible parameters
params = tuple(p for p in model.parameters() if p.requires_grad)
print('Parameters: ', sum(p.numel() for p in params))

# Initialize shapley scores
data_shapley = torch.zeros(len(tokenized_data), device=device)
linear_data_shapley = torch.zeros(len(tokenized_data), device=device)
print('Data Length: ', len(data_shapley))

# Graphs
plt_validation_loss_per_run = []
plt_summed_ghosts_per_run = []
plt_batched_shapley_per_run = []

# TRAIN MODEL
for epoch in range(2):#ModelConfig.max_iters):

    train_size, val_size = 2, 2

    current_mode = 'tr'
    # GET BATCH
    X_batch, y_batch, ix = get_batch_and_indices(tokenized_data, train_size)
    # PAD BATCH
    X_padded, y_padded = pad_batch(X_batch, y_batch)
    # MASK PADDINGS
    attention_mask = X_padded.ne(tokenizer.pad_token_id)
    # FORWARD PASS    
    tr_outputs = model(input_ids=X_padded, attention_mask=attention_mask, labels=y_padded)
    # BACKWARD PASS
    g_tr = torch.autograd.grad(tr_outputs.loss, params)


    current_mode = 'val'
    # GET BATCH
    xb, yb, _ = get_batch_and_indices(tokenized_data, val_size)
    # PAD BATCH
    Xp, yp = pad_batch(xb, yb)
    # MASK PADDINGS
    attention_mask = Xp.ne(tokenizer.pad_token_id)
    # FORWARD PASS
    val_outputs = model(input_ids=Xp, attention_mask=attention_mask, labels=yp)
    # BACKWARD PASS
    g_val = torch.autograd.grad(val_outputs.loss, params, retain_graph=True)

    # Add to graph
    plt_validation_loss_per_run.append(float(val_outputs.loss))

    # Apply the training-loss gradients
    for p, g in zip(params, g_tr):
        p.grad = g
    optimizer.step()

    # SHAPLEY
    # initialize ghost dot prods
    ghost = torch.zeros(len(ix), device=device)
    # sanitize data
    hook_data = resize_embedding_activations(model, hook_data)
    # Calculate ghost dot prods
    for key in hook_data['tr'].keys():
        prec = torch.float32

        #  (a_tr @ a_val.T)
        act = einops.einsum(hook_data['tr'][key]['activation'].to(prec), hook_data['val'][key]['activation'].to(prec),
                            "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (delta_tr @ delta_val.T)
        delta = einops.einsum(hook_data['tr'][key]['delta'].to(prec), hook_data['val'][key]['delta'].to(prec),
                                "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (a@a . d@d)  |  Accumulate dot products on ghost scores.
        ghost += (act.float() * delta.float()).sum(dim=(1,2,3))
        
        if isinstance(key, torch.nn.Linear) and key.bias:
            bias = einops.einsum(hook_data['tr'][key]['delta'].to(prec), hook_data['val'][key]['delta'].to(prec),
                                    "b1 t1 c, b2 t2 c -> b1 b2")
            ghost += bias.sum(dim=(1))

    # LINEAR SHAPLEY
    # initialize ghost dot prods
    linear_ghost = torch.zeros(len(ix), device=device)
    # Calculate ghost dot prods
    for key in hook_data_linear['tr'].keys():
        prec = torch.float32

        #  (a_tr @ a_val.T)
        act = einops.einsum(hook_data['tr'][key]['activation'].to(prec), hook_data['val'][key]['activation'].to(prec),
                            "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (delta_tr @ delta_val.T)
        delta = einops.einsum(hook_data['tr'][key]['delta'].to(prec), hook_data['val'][key]['delta'].to(prec),
                                "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (a@a . d@d)  |  Accumulate dot products on ghost scores.
        linear_ghost += (act.float() * delta.float()).sum(dim=(1,2,3))
        
        if isinstance(key, torch.nn.Linear) and key.bias:
            bias = einops.einsum(hook_data['tr'][key]['delta'].to(prec), hook_data['val'][key]['delta'].to(prec),
                                    "b1 t1 c, b2 t2 c -> b1 b2")
            ghost += bias.sum(dim=(1))
    
    
    # Accumulate dot products on accompanying shapley scores. 
    #   Learning rate is multiplied to show how large the step is for the model update, 
    #   dividing by batch_size estimates attribution of the overall change to each given batch element
    data_shapley[ix] += -ModelConfig.learning_rate * ghost
    linear_data_shapley[ix] += -ModelConfig.learning_rate * linear_ghost

    # Global parameter-gradient dot product: Batched Shapleys
    flat_tr = torch.cat([g.flatten() for g in g_tr])
    flat_val = torch.cat([g.flatten() for g in g_val])
    global_shapley = torch.dot(flat_tr, flat_val)

    # Append to graph points
    plt_summed_ghosts_per_run.append(ghost.detach().sum())
    plt_batched_shapley_per_run.append(global_shapley.detach())

    

    # Log epoch metrics
    mlflow.log_metrics(
        {
            "train_loss": tr_outputs.loss,
            "global_shapley": global_shapley.detach(),
            "val_loss": val_outputs.loss,
            "summed_ghosts_per_run": ghost.detach().sum(),
        },
        step=epoch,
    )
    # Log checkpoint at the end of each epoch
    mlflow.pytorch.log_model(model, name=f"checkpoint_{epoch}")

# REMOVE HOOKS
for hook in hooks:
    hook.remove()

# SAVE VALUES
def untensor(data):
    ls = []
    for val in data:
        ls.append(float(val))
    return ls

with open('linear_vs_trainable.jsonl', 'w', encoding='utf-8') as results_file:
    json.dump(
        {
            'shapley_scores': data_shapley.detach().cpu().tolist(),
            'linear_shapley_scores': linear_data_shapley.detach().cpu().tolist(),
            'validation_loss_per_run': untensor(plt_validation_loss_per_run),
            'summed_ghosts_per_run'  : untensor(plt_summed_ghosts_per_run),
            'batched_shapley_per_run': untensor(plt_batched_shapley_per_run),
        },
        results_file,
        allow_nan=False,
    )
    results_file.write('\n')

# SAVE WEIGHTS
torch.save(model.state_dict(), 'Smol_SFT.pth')


# Log the final trained model
model_info = mlflow.pytorch.log_model(model, name="final_model")