"""Group-instance VAEs: the Context-Aware VAE (CxVAE) and its baselines.

One class covers every model in the experiments, selected by three options:

- ``group_acc``: how the group posterior q(u | {x}) pools over instances.
    - ``None``: deep-set encoder (embed, sum, MLP).
    - ``"mul"``: product of per-instance Gaussians (ML-VAE, Bouchacourt et al. 2018).
    - ``"med"``: average of per-instance Gaussian parameters (GVAE, Hosoya 2019).
- ``inst_cond``: whether the instance encoder sees the group variable,
  q(v_k | x_k, u) (CxVAE), or not, q(v_k | x_k) (all baselines).
- ``reg``: optional adversarial penalty on group information in v.
    - ``"nemeth"``: discriminator on (x_k, v) pairs (Nemeth 2020).
    - ``"ours"``: discriminator on (v, group summary of x) pairs.
"""

import torch
import torch.nn as nn
from torch.distributions import Normal

from src.loss_funcs import adv_disc_loss, adv_enc_loss, elbo_func
from src.networks import Decoder, DecoderGiven, Encoder, GroupEncoder, InstEncoder
from utils.toy_data import U_DIM, V_DIM, X_DIM

GROUP_ACCS = (None, "mul", "med")
REGS = (None, "nemeth", "ours")
DECODERS = ("given", "learned")


def product_of_gaussians(loc, scale, dim=1):
    """Multiply the Gaussian densities N(loc_k, scale_k^2) along ``dim``.

    Returns the parameters of the (normalised) product, which is Gaussian
    with precision equal to the sum of the precisions.
    """
    precision = scale.pow(-2)
    var = 1.0 / torch.sum(precision, dim=dim, keepdim=True)
    loc = var * torch.sum(loc * precision, dim=dim, keepdim=True)
    return loc, var.sqrt()


class Model(nn.Module):
    """A group-instance VAE with its own optimiser(s).

    Args:
        group_acc: group pooling, one of ``GROUP_ACCS``.
        inst_cond: condition the instance encoder on ``u`` (CxVAE).
        reg: adversarial regulariser, one of ``REGS``.
        decoder: ``"given"`` (true generative function) or ``"learned"`` (MLP).
        x_dim, u_dim, v_dim, h_dim: data, latent and hidden sizes.
        xy_ratio: confounding strength gamma, used by the given decoder.
        obs_std: standard deviation of the Gaussian likelihood.
        lr, wd: Adam learning rate and weight decay.
        adv_coeff: weight of the adversarial term in the encoder loss.
    """

    def __init__(
        self,
        group_acc=None,
        inst_cond=True,
        reg=None,
        decoder="given",
        x_dim=X_DIM,
        u_dim=U_DIM,
        v_dim=V_DIM,
        h_dim=32,
        xy_ratio=1.0,
        obs_std=0.1,
        lr=1e-4,
        wd=0.0,
        adv_coeff=1.0,
    ):
        super().__init__()
        if group_acc not in GROUP_ACCS:
            raise ValueError(f"group_acc must be one of {GROUP_ACCS}, got {group_acc!r}")
        if reg not in REGS:
            raise ValueError(f"reg must be one of {REGS}, got {reg!r}")
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}, got {decoder!r}")
        self.group_acc = group_acc
        self.inst_cond = inst_cond
        self.reg = reg
        self.obs_std = obs_std
        self.adv_coeff = adv_coeff

        # Group encoder q(u | {x}): deep set, or per-instance then aggregated
        if group_acc is None:
            self.group_enc = GroupEncoder(x_dim, u_dim, h_dim)
        else:
            self.group_enc = Encoder(x_dim, u_dim, h_dim)

        # Instance encoder: q(v_k | x_k, u) for the CxVAE, q(v_k | x_k) otherwise
        if inst_cond:
            self.inst_enc = InstEncoder(x_dim, u_dim, v_dim, h_dim)
        else:
            self.inst_enc = Encoder(x_dim, v_dim, h_dim)

        # Decoder p(x_k | u, v_k)
        if decoder == "given":
            self.decoder = DecoderGiven(xy_ratio)
        else:
            self.decoder = Decoder(x_dim, u_dim, v_dim, h_dim)

        # Adversary that tries to detect group information in v
        if reg == "nemeth":
            self.adv_v = InstEncoder(x_dim, v_dim, 1, h_dim)
        elif reg == "ours":
            self.adv_u = GroupEncoder(x_dim, u_dim, h_dim)
            self.adv_v = InstEncoder(v_dim, u_dim, 1, h_dim)

        self.model_params = (
            list(self.group_enc.parameters())
            + list(self.inst_enc.parameters())
            + list(self.decoder.parameters())
        )
        self.optimizer = torch.optim.Adam(self.model_params, lr=lr, weight_decay=wd)

        if reg is not None:
            self.adv_params = list(self.adv_v.parameters())
            if reg == "ours":
                self.adv_params += list(self.adv_u.parameters())
            self.optim_adv = torch.optim.Adam(self.adv_params, lr=lr, weight_decay=wd)

    def prior(self, u, v):
        """Standard normal priors p(u) and prod_k p(v_k)."""
        pu = Normal(torch.zeros_like(u), torch.ones_like(u))
        pv = Normal(torch.zeros_like(v), torch.ones_like(v))
        return pu, pv

    def group_posterior(self, x):
        """q(u | {x}) with shape ``[batch_size, 1, u_dim]``."""
        u_loc, u_scale = self.group_enc(x)
        if self.group_acc == "mul":
            u_loc, u_scale = product_of_gaussians(u_loc, u_scale, dim=1)
        elif self.group_acc == "med":
            u_loc = torch.mean(u_loc, dim=1, keepdim=True)
            u_scale = torch.mean(u_scale, dim=1, keepdim=True)
        return Normal(u_loc, u_scale)

    def inference(self, x, mean=False):
        """Infer the latents of a batch of groups.

        Samples (or, with ``mean=True``, takes the posterior means of) the
        group variable, then the instance variables. For the CxVAE the
        instance encoder is conditioned on that same ``u``.

        Returns:
            ``(u, v, qu, qv)``: latents and their posterior distributions.
        """
        qu = self.group_posterior(x)
        u = qu.mean if mean else qu.rsample()

        if self.inst_cond:
            v_loc, v_scale = self.inst_enc(x, u)
        else:
            v_loc, v_scale = self.inst_enc(x)
        qv = Normal(v_loc, v_scale)
        v = qv.mean if mean else qv.rsample()
        return u, v, qu, qv

    def discriminate(self, x, v):
        """Adversary logits: is ``v`` from the same group as ``x``?"""
        if self.reg == "nemeth":
            logits, _ = self.adv_v(x, v)
        elif self.reg == "ours":
            summary, _ = self.adv_u(x)
            logits, _ = self.adv_v(v, summary)
        else:
            raise RuntimeError("discriminate() needs reg='nemeth' or reg='ours'.")
        return logits

    def reconstruct(self, x):
        """Decode the posterior means of a group's own latents."""
        u, v, _, _ = self.inference(x, mean=True)
        return self.decoder(u, v)

    def translate(self, x, y):
        """Combine the instance variables of ``x`` with the group variable of ``y``.

        In the exam-scores setting this is multiple imputation: the scores
        the students of ``y`` would get on the tests taken in ``x``.
        """
        _, v, _, _ = self.inference(x, mean=True)
        u, _, _, _ = self.inference(y, mean=True)
        return self.decoder(u, v)

    def step(self, x):
        """One optimisation step. Returns the negative ELBO of the batch."""
        if self.reg is not None:
            self.optim_adv.zero_grad()
            adv_disc_loss(self, x).backward()
            self.optim_adv.step()

        self.optimizer.zero_grad()
        elbo_loss = elbo_func(self, x)
        loss = elbo_loss
        if self.reg is not None:
            loss = loss + self.adv_coeff * adv_enc_loss(self, x)
        loss.backward()
        self.optimizer.step()
        return elbo_loss.item()
