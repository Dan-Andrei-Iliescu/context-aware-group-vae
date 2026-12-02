import numpy as np
import pytest

from utils.helpers import group_targets, normalized_error, rec_error
from utils.toy_data import U_DIM, V_DIM, X_DIM, generate_dataset, gt_factors, score_function


def test_shapes():
    train, test_a, test_b, test_ab = generate_dataset(
        num_train_batches=3, num_test_batches=2, batch_size=4
    )
    for data in (train, test_a, test_b, test_ab):
        x, u, v = data
        assert u.shape[1:] == (4, 1, U_DIM)
        for x_b, v_b in zip(x, v):
            assert x_b.shape == v_b.shape[:2] + (X_DIM,)
            assert v_b.shape[-1] == V_DIM


def test_translation_sets_share_factors():
    """test_ab has test_b's students on test_a's tests."""
    _, test_a, test_b, test_ab = generate_dataset(
        num_train_batches=1, num_test_batches=2, batch_size=4, noise_std=0.0
    )
    np.testing.assert_array_equal(test_ab[1], test_b[1])
    for v_a, v_ab, u_ab, x_ab in zip(test_a[2], test_ab[2], test_ab[1], test_ab[0]):
        np.testing.assert_array_equal(v_a, v_ab)
        np.testing.assert_allclose(x_ab, score_function(u_ab, v_a, 1.0))


def test_paper_equation_at_full_confounding():
    u = np.array([[[0.3, -1.2]]])
    v = np.array([[[0.7], [-0.4]]])
    x = score_function(u, v, 1.0)
    expected = 2 * 0.3 - (1.2**2 + 1) * v[..., 0]
    np.testing.assert_allclose(x[..., 0], expected)
    np.testing.assert_allclose(x[..., 1], expected)


def test_no_confounding_at_gamma_zero():
    """At gamma = 0, component 0 depends only on delta, component 1 only on alpha."""
    rng = np.random.default_rng(0)
    u, v = gt_factors(1, 8, rng)
    x = score_function(u[0], v[0], 0.0)
    u_new = u[0].copy()
    u_new[..., 1] = rng.normal(size=u_new[..., 1].shape)  # change beta
    u_new[..., 0] += 1.0  # change alpha
    x_new = score_function(u_new, v[0], 0.0)
    np.testing.assert_allclose(x_new[..., 0], x[..., 0])  # unaffected by the student
    np.testing.assert_allclose(x[..., 0], -v[0][..., 0])
    np.testing.assert_allclose(x[..., 1], np.broadcast_to(2 * u[0][..., 0], x[..., 1].shape))


def test_group_targets_and_errors():
    u = np.array([[[1.0, -2.0]], [[0.5, 3.0]]])
    np.testing.assert_allclose(group_targets(u), [[[1.0, 4.0]], [[0.5, 9.0]]])
    assert rec_error([np.ones((2, 3, 2))], [np.zeros((2, 3, 2))]) == pytest.approx(1.0)
    t = [np.random.default_rng(1).normal(size=(100, 1, 2))]
    assert normalized_error(t, t) == pytest.approx(0.0)
    mean_pred = [np.broadcast_to(t[0].mean(axis=(0, 1)), t[0].shape)]
    assert normalized_error(mean_pred, t) == pytest.approx(1.0)
