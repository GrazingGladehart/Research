# Import local decoder-only tranformer.
import torch
from model.nanoGPT import SmallLanguageModel
from model.config import ModelConfig
from matplotlib import pyplot as plt
from data.dataset import Shakespeare


# Validation Run Function
def estimate_val_loss(m):
    m.eval()
    xb, yb = m.get_batch('val')
    logits, loss = m(xb, yb)
    m.train()
    return loss

# Get Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(device)

# Construct Model
model = SmallLanguageModel()
model = model.to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=ModelConfig.learning_rate)

# Enumerate model params
params = tuple(p for p in model.parameters() if p.requires_grad)
print(sum(len(p) for p in params))

# Initialize shapley values
data_shapley = torch.zeros((len(Shakespeare.train_data)), device=device)

# Train Model
for steps in range(ModelConfig.max_iters):

    # Occasionally evaluate the loss on train and val sets
    if steps % ModelConfig.eval_interval == 0:
        losses = estimate_val_loss(model)
        print(f"step {steps}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    # Sample
    xb, yb, ix = model.get_batch_and_indices('train')

    # Forward Passes for Train and Validation
    valLoss = estimate_val_loss(model)
    logits, loss = model(xb,yb) 
    
    print(valLoss, type(valLoss))
    
    # Backward Passes for Train and Validation
    g_val = torch.autograd.grad(valLoss,params)
    g_tr = torch.autograd.grad(loss,params)

    # Dot Prod btw Tr and Val Gradients
    trImpactOnConvergence = sum((gv*gt).sum() for gv,gt in zip(g_val,g_tr))
    print(f"Training impact on convergence: {trImpactOnConvergence}")

    # Update Shapley Vals of the used Data
    data_shapley[ix] += -ModelConfig.learning_rate * trImpactOnConvergence
    plt.scatter(steps, trImpactOnConvergence.detach().cpu())

    # Update Model Parameters    
    optimizer.zero_grad(set_to_none=True)
    for p, g in zip(params, g_tr):
        p.grad = g
    optimizer.step()

plt.show()