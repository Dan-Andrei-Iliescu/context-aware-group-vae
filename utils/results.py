"""Collect per-run CSVs, summarise them across seeds, and plot.

Example::

    python -m utils.results --result_dir results/ours_vs_theirs
"""

import glob
import os

import numpy as np
import pandas as pd

from utils.plots import METRICS, name_assign, plot_results, plot_xy_ratio

RUN_KEYS = [
    "model_name",
    "group_acc",
    "inst_cond",
    "reg",
    "decoder",
    "xy_ratio",
    "seed",
    "num_train_batches",
    "batch_size",
    "lr",
]
HYPER_KEYS = ["num_train_batches", "batch_size", "lr"]


def load_runs(result_dir):
    """Concatenate every run CSV in ``result_dir/runs``."""
    files = sorted(glob.glob(os.path.join(result_dir, "runs", "*.csv")))
    if not files:
        raise FileNotFoundError(f"No run CSVs found in {result_dir}/runs")
    # keep_default_na=False keeps "None" as a string instead of NaN
    return pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)


def per_run_scores(df, num_eval_epochs=10):
    """Average each metric over the last ``num_eval_epochs`` epochs of each run."""
    last = df.groupby(RUN_KEYS)["epoch"].transform("max")
    df = df[df["epoch"] > last - num_eval_epochs]
    scores = df.groupby(RUN_KEYS + ["test_name"])["value"].mean().reset_index()

    # Readable labels; add hyperparameters only if they vary
    scores["label"] = scores["model_name"].map(name_assign)
    varying = [k for k in HYPER_KEYS if scores[k].nunique() > 1]
    if varying:
        scores["label"] += scores[varying].apply(
            lambda r: " (" + ", ".join(f"{k}={r[k]}" for k in varying) + ")", axis=1
        )
    return scores


def summarise(scores):
    """Mean, standard deviation and 95% confidence interval across seeds."""
    summary = (
        scores.groupby(["label", "xy_ratio", "test_name"])["value"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary["ci95"] = 1.96 * summary["std"] / np.sqrt(summary["count"])
    return summary


def results(result_dir="results", num_eval_epochs=10):
    """Write ``final_results.csv`` and the result figures for one experiment."""
    scores = per_run_scores(load_runs(result_dir), num_eval_epochs)
    summary = summarise(scores)
    summary.to_csv(os.path.join(result_dir, "final_results.csv"), index=False)

    table = summary[summary["test_name"].isin(METRICS)].pivot_table(
        index=["label", "xy_ratio"], columns="test_name", values="mean"
    )[[m for m in METRICS if m in set(summary["test_name"])]]
    print(table.round(4).to_string())

    if scores["xy_ratio"].nunique() > 1:
        plot_xy_ratio(scores, result_dir)
    else:
        plot_results(scores, result_dir)
    return summary


if __name__ == "__main__":
    import fire

    fire.Fire(results)
