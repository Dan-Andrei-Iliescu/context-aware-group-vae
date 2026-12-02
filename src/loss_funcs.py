"""Training objectives: the ELBO and the adversarial disentanglement terms."""

import torch
import torch.nn.functional as F
from torch.distributions import kl_divergence


def elbo_func(model, x):
    """Negative ELBO of a group-instance VAE, summed over the batch.

    The posterior is q(u | {x}) prod_k q(v_k | x_k, u) (CxVAE) or
    q(u | {x}) prod_k q(v_k | x_k) (baselines). The same sample of ``u`` is
    used to condition the instance encoder and to decode. The likelihood is
    Gaussian with fixed standard deviation ``model.obs_std``. KL terms are
    computed in closed form against standard normal priors.
    """
    u, v, qu, qv = model.inference(x)
    pu, pv = model.prior(u, v)
    x_loc = model.decoder(u, v)

    nll = torch.sum((x - x_loc) ** 2) / (2 * model.obs_std**2)
    kl_u = torch.sum(kl_divergence(qu, pu))
    kl_v = torch.sum(kl_divergence(qv, pv))
    return nll + kl_u + kl_v


def _pairs(v):
    """Pair each instance with an instance variable from the same group and
    one from a different group.

    ``v_same`` shuffles instances within each group. ``v_other`` takes the
    instance variables of another group (a cyclic shift over the batch, so a
    group is never paired with itself) and shuffles them too. All groups in
    a batch have the same size, so shapes match.
    """
    batch_size, group_size = v.shape[:2]
    if batch_size < 2:
        raise ValueError("Adversarial regularisation needs at least 2 groups per batch.")
    shift = int(torch.randint(1, batch_size, (1,)))
    v_same = v[:, torch.randperm(group_size, device=v.device)]
    v_other = torch.roll(v, shifts=shift, dims=0)
    v_other = v_other[:, torch.randperm(group_size, device=v.device)]
    return v_same, v_other


def adv_disc_loss(model, x):
    """Discriminator loss: tell same-group (x, v) pairs from other-group pairs.

    If the instance variables carry information about their group, the
    discriminator can tell the pairs apart. Only the discriminator is
    trained with this loss, so ``v`` is detached from the encoders.
    """
    with torch.no_grad():
        _, v, _, _ = model.inference(x)
    v_same, v_other = _pairs(v)
    d_same = model.discriminate(x, v_same)
    d_other = model.discriminate(x, v_other)
    return F.binary_cross_entropy_with_logits(
        d_same, torch.ones_like(d_same), reduction="sum"
    ) + F.binary_cross_entropy_with_logits(d_other, torch.zeros_like(d_other), reduction="sum")


def adv_enc_loss(model, x):
    """Encoder loss: make the discriminator maximally uncertain.

    The encoders are trained so that the discriminator predicts 0.5 for both
    kinds of pairs. This confusion objective is bounded, unlike maximising
    the discriminator's loss directly, which makes training more stable.
    Summed like the ELBO so the two are on the same scale.
    """
    _, v, _, _ = model.inference(x)
    v_same, v_other = _pairs(v)
    d_same = model.discriminate(x, v_same)
    d_other = model.discriminate(x, v_other)
    half = torch.full_like(d_same, 0.5)
    return F.binary_cross_entropy_with_logits(
        d_same, half, reduction="sum"
    ) + F.binary_cross_entropy_with_logits(d_other, half, reduction="sum")
