"""Data conversion and evaluation helpers."""

import time

import numpy as np
import torch


def prepare_data(x, device="cpu"):
    """NumPy array ``[batch, group, dim]`` (or ``[group, dim]``) to a float tensor."""
    if x.ndim == 2:
        x = np.expand_dims(x, axis=0)
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def un_prepare_data(x):
    """Tensor to NumPy array."""
    return x.detach().cpu().numpy()


def group_targets(u):
    """Identifiable group factors (alpha, beta^2) for the probes.

    The score depends on beta only through beta^2, so the sign of beta
    cannot be recovered from data by any model.
    """
    return np.concatenate([u[..., 0:1], u[..., 1:2] ** 2], axis=-1)


def rec_error(test_x, x_rec):
    """Mean squared error, averaged over batches (group sizes differ by batch)."""
    return float(np.mean([np.mean((x - rec) ** 2) for x, rec in zip(test_x, x_rec)]))


def normalized_error(preds, targets):
    """MSE of the predictions divided by the variance of the targets, per factor.

    0 means the factors are predicted perfectly; 1 means the predictor does no
    better than always predicting the mean.
    """
    dim = targets[0].shape[-1]
    preds = np.concatenate([p.reshape(-1, dim) for p in preds])
    targets = np.concatenate([t.reshape(-1, dim) for t in targets])
    mse = np.mean((preds - targets) ** 2, axis=0)
    return float(np.mean(mse / np.var(targets, axis=0)))


@torch.no_grad()
def rec_test(model, test_x):
    """Reconstruct every held-out batch from its own posterior means."""
    return [un_prepare_data(model.reconstruct(x)) for x in test_x]


@torch.no_grad()
def trans_test(model, test_x, test_y):
    """Translate every batch of ``test_x`` onto the groups of ``test_y``."""
    return [un_prepare_data(model.translate(x, y)) for x, y in zip(test_x, test_y)]


@torch.no_grad()
def latent_test(model, u_net, v_net, test_x):
    """Probe predictions of the group factors from ``u`` and from ``{v_k}``."""
    u_pred, v_pred = [], []
    for x in test_x:
        u_inf, v_inf, _, _ = model.inference(x, mean=True)
        u_pred.append(un_prepare_data(u_net(u_inf)))
        v_pred.append(un_prepare_data(v_net(v_inf)))
    return u_pred, v_pred


def elapsed_time(start_time):
    """Seconds since ``start_time``, also split into whole minutes and seconds."""
    elapsed = time.time() - start_time
    mins, secs = divmod(elapsed, 60)
    return elapsed, int(mins), int(secs)
