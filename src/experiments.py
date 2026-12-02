"""Run a named experiment: train every condition in parallel, then summarise.

Examples::

    python -m src.experiments --exp_name ours_vs_theirs
    python -m src.experiments --exp_name xy_ratio --seeds "[2,8,32,128,512]"
    python -m src.experiments --exp_name ours_vs_theirs --training False

Experiments:

- ``ours_vs_theirs``: CxVAE vs ML-VAE, GVAE and GVAE-AD (main result).
- ``xy_ratio``: CxVAE vs GVAE as the confounding strength gamma goes 0 -> 1.
- ``sub_ablation``: remove one component at a time from the full model.
- ``ablation``: every combination of group pooling, conditioning and regulariser.
- ``hyper_param``: dataset size, batch size and learning rate for the default model.
- ``just_one``: the default model only (a quick check).
"""

import itertools
import os
import time

from joblib import Parallel, delayed

from src.model import GROUP_ACCS, REGS
from src.train import train
from utils.helpers import elapsed_time
from utils.results import results

# (group_acc, inst_cond, reg) for each named model
CXVAE = (None, True, None)
MLVAE = ("mul", False, None)
GVAE = ("med", False, None)
GVAE_AD = ("med", False, "nemeth")

# Default condition, as in the original code: the ML-VAE baseline
DEFAULTS = {
    "group_acc": "mul",
    "inst_cond": False,
    "reg": None,
    "num_train_batches": 1024,
    "batch_size": 64,
    "lr": 1e-4,
    "xy_ratio": 1.0,
}
NUM_TRAIN_BATCHES_VALS = [256, 1024, 4096]
BATCH_SIZE_VALS = [16, 64, 256]
LR_VALS = [1e-3, 1e-4, 1e-6]
XY_RATIO_VALS = [0.0, 0.1, 0.25, 0.33, 0.5, 0.66, 0.75, 0.9, 1.0]
EXPERIMENTS = (
    "ours_vs_theirs",
    "xy_ratio",
    "sub_ablation",
    "ablation",
    "hyper_param",
    "just_one",
)


def conditions(exp_name, seeds):
    """List of keyword-argument dicts for ``train``, one per run."""

    def cond(model=None, **overrides):
        c = dict(DEFAULTS)
        if model is not None:
            c["group_acc"], c["inst_cond"], c["reg"] = model
        c.update(overrides)
        return c

    if exp_name == "ours_vs_theirs":
        models = [CXVAE, MLVAE, GVAE, GVAE_AD]
        return [cond(m, seed=s) for s in seeds for m in models]

    if exp_name == "xy_ratio":
        return [
            cond(m, seed=s, xy_ratio=xy)
            for s in seeds
            for xy in XY_RATIO_VALS
            for m in [CXVAE, GVAE]
        ]

    if exp_name == "sub_ablation":
        # Full model: deep-set pooling + conditional instance encoder + "ours"
        # regulariser. Each condition swaps out one component.
        models = [
            (None, True, "ours"),  # full model
            ("mul", True, "ours"),  # D: product-of-Gaussians pooling
            ("med", True, "ours"),  # E: averaged pooling
            (None, False, "ours"),  # C: unconditional instance encoder
            (None, True, None),  # CxVAE: no regulariser
            (None, True, "nemeth"),  # A: Nemeth regulariser
        ]
        return [cond(m, seed=s) for s in seeds for m in models]

    if exp_name == "ablation":
        models = list(itertools.product(GROUP_ACCS, (True, False), REGS))
        return [cond(m, seed=s) for s in seeds for m in models]

    if exp_name == "hyper_param":
        grid = list(itertools.product(NUM_TRAIN_BATCHES_VALS, BATCH_SIZE_VALS, LR_VALS))
        return [
            cond(seed=s, num_train_batches=n, batch_size=bs, lr=lr)
            for s in seeds
            for n, bs, lr in grid
        ]

    if exp_name == "just_one":
        return [cond(seed=s) for s in seeds]

    raise ValueError(f"Unknown experiment {exp_name!r}; choose from {EXPERIMENTS}")


def exp(
    exp_name="ours_vs_theirs",
    result_dir="results",
    training=True,
    seeds=(2, 32, 512),
    num_epochs=64,
    num_eval_epochs=10,
    n_jobs=-1,
    device="cpu",
):
    """Train all conditions of ``exp_name`` in parallel, then summarise results.

    Args:
        exp_name: one of ``EXPERIMENTS``.
        result_dir: results go to ``result_dir/exp_name``.
        training: set to False to only re-summarise existing runs.
        seeds: one run per seed and condition; data and weights use the seed.
        num_epochs: training epochs per run.
        num_eval_epochs: metrics are averaged over the last this many epochs.
        n_jobs: parallel runs (-1 = one per CPU core).
        device: "cpu" (recommended: the networks are tiny) or "cuda".
    """
    exp_dir = os.path.join(result_dir, exp_name)
    if training:
        conds = conditions(exp_name, list(seeds))
        print(f"Experiment {exp_name}: {len(conds)} runs")
        start_time = time.time()
        Parallel(n_jobs=n_jobs)(
            delayed(train)(num_epochs=num_epochs, result_path=exp_dir, device=device, **c)
            for c in conds
        )
        _, mins, secs = elapsed_time(start_time)
        print(f"\nExperiment {exp_name} took {mins}m{secs}s to train\n")

    results(result_dir=exp_dir, num_eval_epochs=num_eval_epochs)


if __name__ == "__main__":
    import fire

    fire.Fire(exp)
