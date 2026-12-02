import itertools
import math

import numpy as np
import pytest
import torch

from src.latent_pred import LatentPred, LatentPredMulti
from src.model import GROUP_ACCS, REGS, Model, product_of_gaussians
from src.networks import DecoderGiven
from utils.toy_data import U_DIM, V_DIM, X_DIM, score_function

BATCH, GROUP = 5, 7


@pytest.fixture
def x():
    torch.manual_seed(0)
    return torch.randn(BATCH, GROUP, X_DIM)


def test_product_of_gaussians():
    loc = torch.tensor([[[0.0], [2.0]]])
    scale = torch.ones_like(loc)
    p_loc, p_scale = product_of_gaussians(loc, scale, dim=1)
    assert p_loc.item() == pytest.approx(1.0)
    assert p_scale.item() == pytest.approx(math.sqrt(0.5))


def test_product_of_gaussians_weights_precise_instances():
    loc = torch.tensor([[[0.0], [10.0]]])
    scale = torch.tensor([[[0.01], [100.0]]])
    p_loc, _ = product_of_gaussians(loc, scale, dim=1)
    assert p_loc.item() == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("xy_ratio", [0.0, 0.5, 1.0])
def test_given_decoder_matches_data_generator(xy_ratio):
    rng = np.random.default_rng(0)
    u = rng.normal(size=(BATCH, 1, U_DIM))
    v = rng.normal(size=(BATCH, GROUP, V_DIM))
    expected = score_function(u, v, xy_ratio)
    decoded = DecoderGiven(xy_ratio)(torch.tensor(u), torch.tensor(v))
    np.testing.assert_allclose(decoded.numpy(), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "group_acc,inst_cond,reg", list(itertools.product(GROUP_ACCS, (True, False), REGS))
)
def test_every_model_trains(x, group_acc, inst_cond, reg):
    model = Model(group_acc=group_acc, inst_cond=inst_cond, reg=reg)
    u, v, qu, qv = model.inference(x)
    assert u.shape == (BATCH, 1, U_DIM)
    assert v.shape == (BATCH, GROUP, V_DIM)
    for _ in range(3):
        loss = model.step(x)
        assert math.isfinite(loss)
    assert model.reconstruct(x).shape == x.shape


def test_learned_decoder_trains(x):
    model = Model(decoder="learned")
    assert math.isfinite(model.step(x))


def test_translate_shape(x):
    model = Model()
    y = torch.randn(BATCH, GROUP + 3, X_DIM)
    assert model.translate(x, y).shape == x.shape


def test_instance_encoder_uses_group_variable(x):
    """Changing u changes q(v | x, u) for the CxVAE but not for the baselines."""
    for inst_cond in (True, False):
        model = Model(inst_cond=inst_cond)
        u1, u2 = torch.zeros(BATCH, 1, U_DIM), torch.ones(BATCH, 1, U_DIM)
        args1 = (x, u1) if inst_cond else (x,)
        args2 = (x, u2) if inst_cond else (x,)
        changed = not torch.allclose(model.inst_enc(*args1)[0], model.inst_enc(*args2)[0])
        assert changed == inst_cond


def test_cxvae_learns_on_easy_problem():
    """A short training run should reduce the loss on the real data."""
    from utils.toy_data import generate_dataset

    torch.manual_seed(0)
    train, *_ = generate_dataset(num_train_batches=32, num_test_batches=1, batch_size=16)
    xs = [torch.tensor(b, dtype=torch.float32) for b in train[0]]
    model = Model(lr=1e-3)
    first = np.mean([model.step(b) for b in xs])
    for _ in range(10):
        last = np.mean([model.step(b) for b in xs])
    assert last < first


def test_probes():
    u = torch.randn(BATCH, 1, U_DIM)
    v = torch.randn(BATCH, GROUP, V_DIM)
    target = torch.randn(BATCH, 1, 2)
    assert LatentPred(U_DIM, 2)(u).shape == target.shape
    assert LatentPredMulti(V_DIM, 2)(v).shape == target.shape
    assert math.isfinite(LatentPred(U_DIM, 2).step(u, target))


def test_invalid_options():
    with pytest.raises(ValueError):
        Model(group_acc="sum")
    with pytest.raises(ValueError):
        Model(reg="gan")
