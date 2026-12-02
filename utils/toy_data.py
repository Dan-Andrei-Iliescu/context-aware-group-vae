"""Synthetic exam-scores data with group confounding.

Each group is a student and each instance is one of the tests they took.
The score of student i on test j follows the "varying intercept, varying
slope" mixed model of Gelman & Hill (2006), extended with a parameter
gamma (``xy_ratio``) that controls how strongly the student confounds the
test effect::

    x_ij[0] = gamma * 2 * alpha_i - (beta_i**2 + 1)**gamma * delta_j + eps
    x_ij[1] = 2 * alpha_i - gamma * (beta_i**2 + 1) * delta_j + eps

    alpha_i, beta_i, delta_j ~ N(0, 1),   eps ~ N(0, noise_std**2)

The group variable is u = (alpha, beta), the student's aptitude profile.
The instance variable is v = delta, the test difficulty.

- gamma = 1: both components equal 2 alpha - (beta^2 + 1) delta. Inferring
  delta from a score requires knowing the student, so the data is confounded.
- gamma = 0: component 0 is -delta and component 1 is 2 alpha, so each
  factor can be read off its own component and there is no confounding.

Run ``python -m utils.toy_data`` to plot a sample of the data.
"""

import os

import numpy as np

U_DIM = 2  # (alpha, beta): student aptitude profile
V_DIM = 1  # delta: test difficulty
X_DIM = 2  # two score components


def score_function(u, v, xy_ratio):
    """Noise-free scores for group variables ``u`` and instance variables ``v``.

    Works on NumPy arrays and PyTorch tensors alike, so the same function
    generates the data and serves as the hard-coded decoder.

    Args:
        u: ``[..., 1, U_DIM]`` group variables (alpha, beta).
        v: ``[..., group_size, V_DIM]`` instance variables (delta).
        xy_ratio: confounding strength gamma in [0, 1].

    Returns:
        ``[..., group_size, X_DIM]`` scores.
    """
    alpha, beta, delta = u[..., 0], u[..., 1], v[..., 0]
    slope = beta**2 + 1
    x0 = xy_ratio * 2 * alpha - slope**xy_ratio * delta
    x1 = 2 * alpha - xy_ratio * slope * delta
    if type(delta).__module__.startswith("torch"):
        import torch

        return torch.stack([x0, x1], dim=-1)
    return np.stack([x0, x1], axis=-1)


def gt_factors(num_batches, batch_size, rng, min_num=8, lam=16):
    """Sample ground-truth factors for ``num_batches`` batches of groups.

    All groups in a batch have the same size, ``min_num + Poisson(lam)``,
    which varies across batches.

    Returns:
        u: array ``[num_batches, batch_size, 1, U_DIM]``.
        v: list of ``num_batches`` arrays ``[batch_size, group_size, V_DIM]``.
    """
    num_instances = min_num + rng.poisson(lam=lam, size=num_batches)
    u = rng.normal(size=[num_batches, batch_size, 1, U_DIM])
    v = [rng.normal(size=[batch_size, k, V_DIM]) for k in num_instances]
    return u, v


def generator(u, v, xy_ratio, noise_std, rng):
    """Generate noisy scores, one array ``[batch_size, group_size, X_DIM]`` per batch."""
    x = []
    for u_batch, v_batch in zip(u, v):
        noise = noise_std * rng.normal(size=v_batch.shape[:2] + (X_DIM,))
        x.append(score_function(u_batch, v_batch, xy_ratio) + noise)
    return x


def generate_dataset(
    num_train_batches=1024,
    num_test_batches=128,
    batch_size=64,
    seed=2,
    xy_ratio=1.0,
    noise_std=0.1,
):
    """Build the training set and the three held-out sets used for evaluation.

    - ``test_a``: new students on new tests. Used for reconstruction and the
      latent probes, and as the source of instance variables for translation.
    - ``test_b``: the students of ``test_ab`` on different tests. Used as the
      source of group variables for translation.
    - ``test_ab``: the students of ``test_b`` on the tests of ``test_a``. The
      ground truth for translating ``test_a`` onto the students of ``test_b``.

    Each set is a list ``[x, u, v]`` as returned by ``gt_factors`` and
    ``generator``. No test student appears in the training set.
    """
    rng = np.random.default_rng(seed)

    def make(u, v):
        return [generator(u, v, xy_ratio, noise_std, rng), u, v]

    train_u, train_v = gt_factors(num_train_batches, batch_size, rng)
    train_data = make(train_u, train_v)

    test_a_u, test_a_v = gt_factors(num_test_batches, batch_size, rng)
    test_a = make(test_a_u, test_a_v)

    test_ab_u, _ = gt_factors(num_test_batches, batch_size, rng)
    test_ab = make(test_ab_u, test_a_v)

    _, test_b_v = gt_factors(num_test_batches, batch_size, rng)
    test_b = make(test_ab_u, test_b_v)

    return train_data, test_a, test_b, test_ab


def main(result_dir="results/data", xy_ratio=1.0, seed=2):
    """Plot a few groups of the dataset and an example translation target."""
    from utils.plots import plot_data, plot_trans

    os.makedirs(result_dir, exist_ok=True)
    _, test_a, test_b, test_ab = generate_dataset(
        num_train_batches=1, num_test_batches=1, seed=seed, xy_ratio=xy_ratio
    )
    plot_data(test_a[0][0], os.path.join(result_dir, "data"))
    plot_trans(
        test_a[0][0][0],
        test_b[0][0][0],
        None,
        test_ab[0][0][0],
        os.path.join(result_dir, "translation_target"),
    )
    print(f"Saved data plots to {result_dir}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
