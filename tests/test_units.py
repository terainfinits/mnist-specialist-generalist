"""Fast unit tests (no data download)."""

import numpy as np
import pytest
import torch

from specgen.config import PRESETS, Config
from specgen.data import CANVAS, K_MAX, crop_pad, make_multi_flexible, multihot, pad_fashion
from specgen.models import Generalist, Specialist
from specgen.mtl import mgda_weights, pcgrad
from specgen.pareto.evaluator import exact_hv_2d, nd_matrix


def test_override_rejects_typos():
    with pytest.raises(TypeError):
        Config().override(minres_iter=24)
    assert Config().override(minres_iters=7).minres_iters == 7


def test_presets_are_configs():
    for name, cfg in PRESETS.items():
        assert isinstance(cfg, Config)
        assert cfg.run_name == name
        if cfg.run_generalist:
            assert set(cfg.classes) == set(range(10))


def test_nd_and_hv_2d():
    a = np.array([[0.2, 0.8], [0.5, 0.5], [0.6, 0.6], [0.8, 0.2]])
    front = nd_matrix(a)
    assert len(front) == 3 and not any((front == [0.6, 0.6]).all(axis=1))
    # Union of rectangles against reference (1, 1).
    assert exact_hv_2d(front, np.array([1.0, 1.0])) == pytest.approx(0.8 * 0.2 + 0.5 * 0.3 + 0.2 * 0.3)


def test_mgda_balances_opposite_gradients():
    G = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    assert torch.allclose(mgda_weights(G), torch.tensor([0.5, 0.5]), atol=1e-6)


def test_pcgrad_removes_conflict():
    G = torch.tensor([[1.0, 1.0], [-1.0, 0.0]])
    out = pcgrad(G)
    assert torch.isfinite(out).all()


def test_canvas_and_crops():
    imgs = np.random.RandomState(0).randint(0, 255, (20, 28, 28)).astype(np.uint8)
    labels = np.arange(20) % 10
    X, Y, P = make_multi_flexible(imgs, labels, 5, seed=1)
    assert X.shape == (5, CANVAS, CANVAS) and Y.shape == (5, K_MAX) and P.shape == (5, K_MAX, 2)
    assert ((Y != -1).sum(1) >= 2).all()
    assert crop_pad(X, P, 0).shape == X.shape
    assert pad_fashion(imgs).shape == (20, CANVAS, CANVAS)
    assert multihot(Y).shape == (5, 10)


@pytest.mark.parametrize("backbone", ["cnn", "resnet18"])
def test_model_shapes(backbone):
    x = torch.zeros(2, 1, CANVAS, CANVAS)
    assert Specialist(backbone)(x).shape == (2, 2)
    assert Generalist(backbone)(x).shape == (2, 10, 2)
