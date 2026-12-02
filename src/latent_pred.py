"""Probes that measure what the learned latents know about the true group factors.

Both probes are trained alongside the model on detached posterior means and
evaluated on held-out groups:

- ``LatentPred`` predicts the group factors from the inferred group variable
  ``u``. Low error means ``u`` captures the group.
- ``LatentPredMulti`` predicts the group factors from the set of inferred
  instance variables ``{v_k}`` of a group. Low error means group
  information has leaked into the instance variables.
"""

import torch
import torch.nn as nn


class LatentPred(nn.Module):
    """MLP probe from the group variable ``u`` to the group factors."""

    def __init__(self, z_dim, target_dim, h_dim=32, lr=1e-3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, h_dim), nn.Softplus(), nn.Linear(h_dim, target_dim)
        )
        self.optim = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, z):
        return self.net(z)

    def step(self, z_inf, target):
        self.optim.zero_grad()
        loss = torch.mean((self(z_inf) - target) ** 2)
        loss.backward()
        self.optim.step()
        return loss.item()


class LatentPredMulti(nn.Module):
    """Deep-set probe from the instance variables ``{v_k}`` to the group factors.

    Mean pooling makes the probe insensitive to the size of the group.
    """

    def __init__(self, v_dim, target_dim, h_dim=32, lr=1e-3):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(v_dim, h_dim), nn.Softplus(), nn.Linear(h_dim, h_dim))
        self.head = nn.Sequential(nn.Softplus(), nn.Linear(h_dim, target_dim))
        self.optim = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, v):
        pooled = torch.mean(self.embed(v), dim=1, keepdim=True)
        return self.head(pooled)

    def step(self, v_inf, target):
        self.optim.zero_grad()
        loss = torch.mean((self(v_inf) - target) ** 2)
        loss.backward()
        self.optim.step()
        return loss.item()
