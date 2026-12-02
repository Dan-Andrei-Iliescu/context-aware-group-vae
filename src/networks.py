"""Neural networks for the group-instance VAEs.

Shapes used throughout: a batch of groups is a tensor ``x`` of shape
``[batch_size, group_size, x_dim]``. Group variables ``u`` have shape
``[batch_size, 1, u_dim]`` and instance variables ``v`` have shape
``[batch_size, group_size, v_dim]``.
"""

import torch
import torch.nn as nn

from utils.toy_data import score_function

# Lower bound on predicted standard deviations, for numerical stability.
MIN_SCALE = 1e-4


class Encoder(nn.Module):
    """Per-instance diagonal Gaussian q(z_k | x_k).

    Used as the unconditional instance encoder q(v_k | x_k), and as the
    per-instance group encoder for the ML-VAE ("mul") and GVAE ("med")
    baselines, whose outputs are then aggregated over the group.
    """

    def __init__(self, x_dim, z_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, h_dim)
        self.fc41 = nn.Linear(h_dim, z_dim)
        self.fc42 = nn.Linear(h_dim, z_dim)
        self.act = nn.Softplus()

    def forward(self, x):
        hidden = self.act(self.fc1(x))
        hidden = self.act(self.fc2(hidden))
        hidden = self.act(self.fc3(hidden))
        z_loc = self.fc41(hidden)
        z_scale = nn.functional.softplus(self.fc42(hidden)) + MIN_SCALE
        return z_loc, z_scale


class GroupEncoder(nn.Module):
    """Deep-set group encoder q(u | {x_k}).

    Embeds every instance, sums the embeddings over the group (so evidence
    accumulates as the group grows), then maps the pooled embedding to a
    diagonal Gaussian. Output shapes: ``[batch_size, 1, u_dim]``.
    """

    def __init__(self, x_dim, u_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, h_dim)
        self.fc41 = nn.Linear(h_dim, u_dim)
        self.fc42 = nn.Linear(h_dim, u_dim)
        self.act = nn.Softplus()

    def forward(self, x):
        hidden = self.act(self.fc1(x))
        hidden = self.fc2(hidden)
        hidden = torch.sum(hidden, dim=1, keepdim=True)
        hidden = self.act(self.fc3(hidden))
        u_loc = self.fc41(hidden)
        u_scale = nn.functional.softplus(self.fc42(hidden)) + MIN_SCALE
        return u_loc, u_scale


class InstEncoder(nn.Module):
    """Context-aware instance encoder q(v_k | x_k, u).

    The defining component of the CxVAE: the embedding of each observation
    is concatenated with the group variable ``u`` of its group before the
    posterior parameters are computed. ``u`` may have a singleton group
    dimension (it is broadcast over the group) or one entry per instance.
    """

    def __init__(self, x_dim, u_dim, v_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(x_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim + u_dim, h_dim + u_dim)
        self.fc41 = nn.Linear(h_dim + u_dim, v_dim)
        self.fc42 = nn.Linear(h_dim + u_dim, v_dim)
        self.act = nn.Softplus()

    def forward(self, x, u):
        hidden = self.act(self.fc1(x))
        hidden = self.fc2(hidden)
        u = u.expand(-1, hidden.shape[1], -1)
        hidden = torch.cat([hidden, u], dim=-1)
        hidden = self.act(self.fc3(hidden))
        v_loc = self.fc41(hidden)
        v_scale = nn.functional.softplus(self.fc42(hidden)) + MIN_SCALE
        return v_loc, v_scale


class Decoder(nn.Module):
    """Learned decoder: the mean of p(x_k | u, v_k) as an MLP."""

    def __init__(self, x_dim, u_dim, v_dim, h_dim):
        super().__init__()
        self.fc1 = nn.Linear(u_dim + v_dim, h_dim)
        self.fc2 = nn.Linear(h_dim, h_dim)
        self.fc3 = nn.Linear(h_dim, h_dim)
        self.fc4 = nn.Linear(h_dim, x_dim)
        self.act = nn.ReLU()

    def forward(self, u, v):
        u = u.expand(-1, v.shape[1], -1)
        z = torch.cat([u, v], dim=-1)
        hidden = self.act(self.fc1(z))
        hidden = self.act(self.fc2(hidden))
        hidden = self.act(self.fc3(hidden))
        return self.fc4(hidden)


class DecoderGiven(nn.Module):
    """Hard-coded decoder: the true data-generating function (no parameters).

    Fixing the decoder to the generative model makes the latent variables
    identifiable, so differences between models come only from their
    encoders. See ``utils.toy_data.score_function``.
    """

    def __init__(self, xy_ratio):
        super().__init__()
        self.xy_ratio = xy_ratio

    def forward(self, u, v):
        return score_function(u, v, self.xy_ratio)
