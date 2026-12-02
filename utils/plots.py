"""Figures for the data, translations and experiment results (matplotlib)."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# model_name ("<inst_cond>_<reg>_<group_acc>") -> name used in the paper
NAMES = {
    "True_None_None": "CxVAE",
    "False_None_mul": "ML-VAE",
    "False_None_med": "GVAE",
    "False_nemeth_med": "GVAE-AD",
    "True_ours_None": "CxVAE + adv.",
    "True_nemeth_None": "A",
    "False_ours_None": "C",
    "True_ours_mul": "D",
    "True_ours_med": "E",
}
ORDER = list(NAMES.values())
COLOURS = {
    "CxVAE": "#D36135",
    "CxVAE + adv.": "#E8A87C",
    "ML-VAE": "#41658A",
    "GVAE": "#79B473",
    "GVAE-AD": "#5C7065",
}
DEFAULT_COLOUR = "#4C3957"

# metric -> (title, which direction is better)
METRICS = {
    "rec_error": ("Holdout reconstruction error", "lower is better"),
    "trans_error": ("Translation (imputation) error", "lower is better"),
    "u_error": ("Group factors from u", "lower is better"),
    "v_error": ("Group factors from v (leakage)", "higher is better"),
    "disent_gap": ("Disentanglement gap", "higher is better"),
}


def name_assign(model_name):
    return NAMES.get(model_name, model_name)


def _order(labels):
    """Sort labels as in ``ORDER``, then alphabetically."""

    def key(label):
        base = label.split(" (")[0]
        return (ORDER.index(base) if base in ORDER else len(ORDER), label)

    return sorted(labels, key=key)


def _colour(label):
    return COLOURS.get(label.split(" (")[0], DEFAULT_COLOUR)


def _save(fig, path):
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_data(x, result_path, num_groups=5):
    """Strip plot of the scores (component 0) of a few students."""
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, group in enumerate(x[:num_groups]):
        ax.scatter(group[:, 0], np.full(len(group), i), marker="|", s=300, color=DEFAULT_COLOUR)
        ax.plot(np.mean(group[:, 0]), i, "o", color="#D36135")
    ax.set_yticks(range(min(num_groups, len(x))))
    ax.set_xlabel("Test score (component 0)")
    ax.set_ylabel("Student")
    ax.set_title("Each row is one student's scores; the dot is their mean")
    _save(fig, result_path)


def plot_trans(x, y, trans, target, result_path):
    """Translation of one group: source tests, target student, result.

    Args:
        x: ``[K, 2]`` scores of the source student (provides the tests).
        y: ``[L, 2]`` scores of the target student on other tests.
        trans: ``[K, 2]`` predicted scores of the target student on the
            source tests, or None to plot the data only.
        target: ``[K, 2]`` true scores of the target student on those tests.
    """
    rows = [("Target student\n(other tests)", y), ("Source student", x)]
    fig, ax = plt.subplots(figsize=(6, 2.5))
    for i, (_, vals) in enumerate(rows):
        ax.scatter(vals[:, 0], np.full(len(vals), i + 1), marker="|", s=300, color="grey")
    ax.scatter(target[:, 0], np.zeros(len(target)), marker="|", s=300, color="black", label="truth")
    if trans is not None:
        ax.scatter(
            trans[:, 0],
            np.zeros(len(trans)) - 0.15,
            marker="|",
            s=300,
            color="#D36135",
            label="translation",
        )
        ax.legend(loc="upper right", fontsize=8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Target student\n(source tests)"] + [r[0] for r in rows])
    ax.set_xlabel("Test score (component 0)")
    _save(fig, result_path)


def plot_results(scores, result_dir):
    """Box plot of each metric across seeds, one box per model."""
    labels = _order(scores["label"].unique())
    metrics = [m for m in METRICS if m in set(scores["test_name"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.8))
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        data = [
            scores[(scores["test_name"] == metric) & (scores["label"] == lab)]["value"]
            for lab in labels
        ]
        box = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, lab in zip(box["boxes"], labels):
            patch.set_facecolor(_colour(lab))
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        title, better = METRICS[metric]
        ax.set_title(f"{title}\n({better})", fontsize=10)
    fig.tight_layout()
    _save(fig, os.path.join(result_dir, "results"))


def plot_xy_ratio(scores, result_dir):
    """Each metric against confounding strength gamma: mean and 95% CI over seeds."""
    metrics = [m for m in METRICS if m in set(scores["test_name"])]
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 3.4))
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        df = scores[scores["test_name"] == metric]
        for lab in _order(df["label"].unique()):
            stats = (
                df[df["label"] == lab].groupby("xy_ratio")["value"].agg(["mean", "std", "count"])
            )
            ci = 1.96 * stats["std"].fillna(0) / np.sqrt(stats["count"])
            ax.plot(stats.index, stats["mean"], "o-", label=lab, color=_colour(lab), ms=3)
            ax.fill_between(
                stats.index, stats["mean"] - ci, stats["mean"] + ci, color=_colour(lab), alpha=0.2
            )
        title, better = METRICS[metric]
        ax.set_title(f"{title}\n({better})", fontsize=10)
        ax.set_xlabel("Confounding strength $\\gamma$")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    _save(fig, os.path.join(result_dir, "xy_ratio"))
