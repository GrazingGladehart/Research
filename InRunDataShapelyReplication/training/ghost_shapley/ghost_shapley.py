# NOTE: get_batch has different parameters than in .ipynb
import json
import torch
import einops
from model.nanoGPT import SmallLanguageModel
from model.config import ModelConfig
from data.dataset import Shakespeare
from matplotlib import pyplot as plt


# Hook Functions
def forward_hook(module, input, output):
    hook_data[current_mode][module] = {'activation': input[0].detach()}

def backward_hook(module, grad_input, grad_output):
    hook_data[current_mode][module]['delta'] = grad_output[0].detach()

# Validation Run
def estimate_val_loss(m):
    xb, yb = m.get_batched_data(Shakespeare.test_data)
    _, loss = m(xb, yb)
    return loss

# Construct Model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)
model = SmallLanguageModel()
model = model.to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=ModelConfig.learning_rate)

# Graphs
plt_shapleys = []
plt_ghost_shapleys = []

# Hooked deltas and activations
hook_data = {'tr': {}, 'val': {} }

# Hook each layer and register forward and backward passes
for name, module in model.named_modules():
    if isinstance(module, torch.nn.Linear):
        fhook = module.register_forward_hook(forward_hook)
        bhook = module.register_full_backward_hook(backward_hook)
        hook_data['tr'][module] = {}
        hook_data['val'][module] = {}
# Set node btw train and validation for hooking data
current_mode = None

# Enumerate model parameters to tuple
params = tuple(p for p in model.parameters() if p.requires_grad)
print('Parameters: ', sum(p.numel() for p in params),end=', ')

# Initialize shapley values for all data points to zero
data_shapley = torch.zeros((len(Shakespeare.train_data)), device=device)
print('Data Length: ', len(data_shapley))


# Train Model
for steps in range(ModelConfig.max_iters):
    # Sample
    xb, yb, ix = model.get_batched_data_and_indices(Shakespeare.train_data)

    # Evaluate Loss with respect to validation run
    current_mode = 'val'
    valLoss = estimate_val_loss(model)
    g_val = torch.autograd.grad(valLoss, params, retain_graph=True)

    # Evaluate Loss with respect to training run
    current_mode = 'tr'
    logits, loss = model(xb,yb)
    g_tr = torch.autograd.grad(loss, params)

    # Apply the training-loss gradients.
    for p, g in zip(params, g_tr):
        p.grad = g
    optimizer.step()

    # Calculate ghost dot prods
    ghost = torch.zeros(ModelConfig.batch_size, device=device)
    for key in hook_data['tr'].keys():
        #  (a_tr @ a_val.T)
        x = einops.einsum(hook_data['tr'][key]['activation'], hook_data['val'][key]['activation'],
                            "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (delta_tr @ delta_val.T)
        delta = einops.einsum(hook_data['tr'][key]['delta'], hook_data['val'][key]['delta'],
                                "b1 t1 c, b2 t2 c -> b1 b2 t1 t2")
        #  (aa . dd)
        bias = einops.einsum(hook_data['tr'][key]['delta'], hook_data['val'][key]['delta'],
                                "b1 t1 c, b2 t2 c -> b1 b2")
        # Accumulate dot products on ghost scores.
        ghost += (x * delta).sum(dim=(1,2,3))
        ghost += bias.sum(dim=(1))
    
    # Accumulate dot products on accompanying shapley scores. 
    #   Learning rate is multiplied to show how large the step is for the model update, 
    #   dividing by batch_size estimates attribution of the overall change to each given batch element
    data_shapley[ix] += -ModelConfig.learning_rate * ghost

    # Global parameter-gradient dot product: Batched Shapleys
    flat_tr = torch.cat([g.flatten() for g in g_tr])
    flat_val = torch.cat([g.flatten() for g in g_val])
    global_shapley = torch.dot(flat_tr, flat_val)

    # Sum of individual ghost contributions
    layer_ghost = ghost.sum()

    # Append to graph points
    plt_ghost_shapleys.append(layer_ghost.sum().detach())
    plt_shapleys.append(global_shapley.detach())


# Remove hooks
fhook.remove()
bhook.remove()

# Create Graph of Ghost Shapleys vs Batched Shapleys
plt.scatter(range(ModelConfig.max_iters),  plt_ghost_shapleys.cpu(), color='orange', label='Ghost Shapleys')
plt.scatter(range(ModelConfig.max_iters),  plt_shapleys.cpu(), color='red', label='Batched Shapleys')
plt.xlabel('Training Run')
plt.ylabel('Shapley Value')
plt.legend()
plt.title("Accuracy of Batched Shapleys vs \n Ghost Shapleys Derived from Linear Layers")
plt.savefig('ghostVBatched.png', dpi=150, bbox_inches="tight")


# Create Graph of shapley Data Accumulation
plt.plot(range(len(data_shapley)), data_shapley.cpu(), color='blue', label='Shapley Values')
plt.xlabel('Training Data Index')
plt.ylabel('Shapley Value')
plt.title("Accumulated Shapley Values for Training Data")
plt.savefig('shapleyAccumulation.png', dpi=150, bbox_inches="tight")

# Save the accumulated data values and plotted series as one JSONL record.
with open('shapley_results.jsonl', 'w', encoding='utf-8') as results_file:
    json.dump(
        {
            'data_shapley': data_shapley.detach().cpu().tolist(),
            'plt_shapleys': [value.detach().cpu().item() for value in plt_shapleys],
            'plt_ghost_shapleys': [
                value.detach().cpu().item() for value in plt_ghost_shapleys
            ],
        },
        results_file,
        allow_nan=False,
    )
    results_file.write('\n')
