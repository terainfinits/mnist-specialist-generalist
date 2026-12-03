"""Unit tests for specgen.trials.safe_refine (synthetic data, no download)."""

import numpy as np
import pytest
import torch

from specgen.config import Config
from specgen.data import CANVAS, N_CLASSES
from specgen.models import Generalist
from specgen.pareto.explore import checkpoint, set_seed
from specgen.pareto.refine import run_refinement
from specgen.pipeline import GeneralistRun
from specgen.tracking import start_run
from specgen.trials.safe_refine import (
    SafeRefineConfig,
    backbone_layers,
    crosscheck,
    head_stage,
    safe_direction,
    safe_topdown_refine,
)


@pytest.mark.parametrize("seed", range(5))
def test_safe_direction_kkt(seed):
    gen = torch.Generator().manual_seed(seed)
    G = torch.randn(9, 300, generator=gen, dtype=torch.float64)
    g = torch.randn(300, generator=gen, dtype=torch.float64) - 0.5 * G.sum(0)  # force conflicts
    d, lam = safe_direction(g, G)
    scale = float(G.norm(dim=1).max() * g.norm())
    assert (lam >= 0).all()
    assert (G @ d >= -1e-8 * scale).all()  # protected losses do not rise (first order)
    assert torch.allclose(d, g + lam @ G)
    assert float(g @ d) == pytest.approx(float(d @ d), rel=1e-6, abs=1e-8 * scale)  # still descends target
    assert float((lam * (G @ d)).abs().max()) <= 1e-6 * scale  # complementary slackness


def test_safe_direction_without_conflict_is_plain_gradient():
    G = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    g = torch.tensor([2.0, 3.0])
    d, lam = safe_direction(g, G)
    assert torch.equal(d, g) and torch.equal(lam, torch.zeros(2))
    d, _ = safe_direction(g, None)
    assert torch.equal(d, g)


def _setup(tmp_path, **changes):
    cfg = Config().override(
        run_name="test-safe",
        results_root=str(tmp_path),
        show_plots=False,
        device="cpu",
        bs=16,
        refine_steps=6,
        refine_every=2,
        **changes,
    )
    rt = start_run(cfg)
    rng = np.random.RandomState(0)

    def split(n, soft):
        x = torch.from_numpy(rng.randint(0, 255, (n, CANVAS, CANVAS)).astype(np.uint8))
        y = torch.from_numpy(rng.rand(n, N_CLASSES).astype(np.float32))
        return x, (y if soft else (y > 0.7).float())

    train, valid, test = split(96, True), split(48, False), split(48, False)
    set_seed(0)
    initial = Generalist("cnn")
    source = checkpoint(rt, initial, "Source", valid)
    gen = GeneralistRun(train, valid, test, initial, source)
    gen.source = source
    return rt, gen


def test_backbone_layers_top_down():
    names = [n for n, _ in backbone_layers(Generalist("cnn"), 5)]
    assert names == ["backbone.5", "backbone.1"]


def test_head_stage_dominates_head_only(tmp_path):
    rt, gen = _setup(tmp_path)
    cfg = rt.cfg
    heads = np.argsort(-gen.source["objectives"])[: cfg.refine_heads].tolist()
    ref = run_refinement(rt, gen.initial, gen.source, gen.train, gen.valid, "head", "Head-only", heads)
    model = Generalist("cnn")
    point, history = head_stage(
        rt, model, gen.source, gen.train, gen.valid, cfg.refine_steps, cfg.refine_lr, cfg.refine_every,
        cfg.refine_heads, cfg.seed + 101, "heads",
    )
    src = gen.source["objectives"]
    assert point["composition_error"] <= 1e-6
    assert np.all(point["objectives"] <= src + 1e-7)  # Pareto improvement over the source
    # Same trajectory as Head-only for its target heads, checked at the same steps.
    for a, b in zip(ref["history"], history):
        assert a["step"] == b["step"]
        np.testing.assert_allclose(a["objectives"][heads], b["objectives"][heads], rtol=0, atol=1e-6)
    if ref["best"] is not None:
        assert np.all(point["objectives"] <= ref["best"]["objectives"] + 1e-6)


def test_full_method_meets_guarantees(tmp_path):
    rt, gen = _setup(tmp_path)
    cfg = rt.cfg
    heads = np.argsort(-gen.source["objectives"])[: cfg.refine_heads].tolist()
    gen.refinements["Head-only"] = run_refinement(
        rt, gen.initial, gen.source, gen.train, gen.valid, "head", "Head-only", heads
    )
    result = safe_topdown_refine(rt, gen, SafeRefineConfig(max_degradation=0.01))
    assert gen.refine_groups["Safe top-down"][0] is result["accepted"]
    assert result["stages"], "at least the head stage runs"
    _, checks = crosscheck(rt, gen)
    bools = {k: v for k, v in checks.items() if isinstance(v, bool)}
    assert bools and all(bools.values()), checks
    assert (rt.run_dir / "reports" / "try_safe_refinement_stages.csv").exists()
    assert (rt.run_dir / "reports" / "try_refinement_comparison.csv").exists()
