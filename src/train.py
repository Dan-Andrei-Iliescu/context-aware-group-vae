"""Train and evaluate one model on one dataset.

Example::

    python -m src.train --inst_cond True --num_epochs 8
"""

import os
import time

import numpy as np
import pandas as pd
import torch

from src.latent_pred import LatentPred, LatentPredMulti
from src.model import Model
from utils.helpers import (
    elapsed_time,
    group_targets,
    latent_test,
    normalized_error,
    prepare_data,
    rec_error,
    rec_test,
    trans_test,
)
from utils.plots import plot_trans
from utils.toy_data import U_DIM, V_DIM, generate_dataset


def train(
    group_acc=None,
    inst_cond=True,
    reg=None,
    decoder="given",
    num_train_batches=1024,
    batch_size=64,
    num_test_batches=128,
    num_epochs=64,
    test_freq=16,
    lr=1e-4,
    wd=0.0,
    adv_coeff=1.0,
    obs_std=0.1,
    noise_std=0.1,
    xy_ratio=1.0,
    seed=2,
    result_path="results",
    device="cpu",
    num_threads=1,
    verbose=True,
):
    """Train one model, evaluating on held-out groups after every epoch.

    Metrics (all on held-out students):

    - ``rec_error``: MSE of reconstructing a group from its own latents.
    - ``trans_error``: MSE of translation, i.e. multiple imputation of the
      scores the students of ``test_b`` would get on the tests of ``test_a``.
    - ``u_error``: normalised error of the probe predicting the true group
      factors from ``u`` (lower is better).
    - ``v_error``: normalised error of the probe predicting the true group
      factors from ``{v_k}`` (higher is better: no group information in v).
    - ``disent_gap``: ``v_error - u_error`` (higher is better).

    One CSV of per-epoch metrics is written to ``result_path/runs/``, so
    parallel runs never write to the same file.

    Returns:
        Dict of the final epoch's metrics.
    """
    if device == "cpu" and num_threads:
        torch.set_num_threads(num_threads)
    torch.manual_seed(seed)

    model_name = f"{inst_cond}_{reg}_{group_acc}"
    run_id = (
        f"{model_name}_xy{xy_ratio}_n{num_train_batches}_bs{batch_size}_lr{lr}_{decoder}_seed{seed}"
    )
    run_dir = os.path.join(result_path, "runs")
    fig_dir = os.path.join(result_path, "figures")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Data: the same seed gives every model the same dataset
    train_data, test_a, test_b, test_ab = generate_dataset(
        num_train_batches=num_train_batches,
        num_test_batches=num_test_batches,
        batch_size=batch_size,
        seed=seed,
        xy_ratio=xy_ratio,
        noise_std=noise_std,
    )
    train_x = [prepare_data(x, device) for x in train_data[0]]
    train_t = [prepare_data(group_targets(u), device) for u in train_data[1]]
    test_a_x, test_b_x, test_ab_x = test_a[0], test_b[0], test_ab[0]
    test_a_xt = [prepare_data(x, device) for x in test_a_x]
    test_b_xt = [prepare_data(x, device) for x in test_b_x]
    test_a_t = list(group_targets(test_a[1]))

    # Model and probes
    model = Model(
        group_acc=group_acc,
        inst_cond=inst_cond,
        reg=reg,
        decoder=decoder,
        xy_ratio=xy_ratio,
        obs_std=obs_std,
        lr=lr,
        wd=wd,
        adv_coeff=adv_coeff,
    ).to(device)
    u_net = LatentPred(U_DIM, target_dim=2).to(device)
    v_net = LatentPredMulti(V_DIM, target_dim=2).to(device)

    config = {
        "model_name": model_name,
        "group_acc": str(group_acc),
        "inst_cond": inst_cond,
        "reg": str(reg),
        "decoder": decoder,
        "xy_ratio": xy_ratio,
        "seed": seed,
        "num_train_batches": num_train_batches,
        "batch_size": batch_size,
        "lr": lr,
    }
    rows = []
    start_time = time.time()
    for epoch in range(1, num_epochs + 1):
        # Training
        model.train()
        losses = []
        for x, target in zip(train_x, train_t):
            losses.append(model.step(x))
            with torch.no_grad():
                u_inf, v_inf, _, _ = model.inference(x, mean=True)
            u_net.step(u_inf, target)
            v_net.step(v_inf, target)

        # Evaluation on held-out students
        model.eval()
        rec_err = rec_error(test_a_x, rec_test(model, test_a_xt))
        trans = trans_test(model, test_a_xt, test_b_xt)
        trans_err = rec_error(test_ab_x, trans)
        u_pred, v_pred = latent_test(model, u_net, v_net, test_a_xt)
        u_err = normalized_error(u_pred, test_a_t)
        v_err = normalized_error(v_pred, test_a_t)
        metrics = {
            "train_loss": float(np.mean(losses)),
            "rec_error": rec_err,
            "trans_error": trans_err,
            "u_error": u_err,
            "v_error": v_err,
            "disent_gap": v_err - u_err,
        }
        rows += [
            {"test_name": name, "value": value, "epoch": epoch, **config}
            for name, value in metrics.items()
        ]

        if epoch % test_freq == 0 or epoch == num_epochs:
            plot_trans(
                test_a_x[0][0],
                test_b_x[0][0],
                trans[0][0],
                test_ab_x[0][0],
                os.path.join(fig_dir, f"{run_id}_trans"),
            )
            if verbose:
                _, mins, secs = elapsed_time(start_time)
                print(
                    f"> {run_id} epoch {epoch}/{num_epochs} ({mins}m{secs}s): "
                    f"rec {rec_err:.4f}, trans {trans_err:.4f}, "
                    f"u_err {u_err:.3f}, v_err {v_err:.3f}"
                )

    pd.DataFrame(rows).to_csv(os.path.join(run_dir, f"{run_id}.csv"), index=False)
    return metrics


if __name__ == "__main__":
    import fire

    fire.Fire(train)
