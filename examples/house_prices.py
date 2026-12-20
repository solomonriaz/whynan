"""A small regression that trains happily for a while, and then does not."""

import torch
import torch.nn.functional as F
from torch import nn

import whynan

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))
optimizer = torch.optim.AdamW(model.parameters(), 1e-3)


def step(batch):
    features, price = batch
    optimizer.zero_grad()
    loss = F.mse_loss(model(features).squeeze(1), torch.log(price))
    loss.backward()
    optimizer.step()
    return loss


step = whynan.watch(step, model, optimizer)  # the only line that was added

for n in range(10_000):
    features = torch.randn(64, 8)
    price = torch.exp(features[:, 0] + 0.1 * torch.randn(64))
    if n == 412:
        price[17] = -1.0  # somebody's export used -1 for "unknown"
    step((features, price))
