"""Unit tests for specgen.trials.label_mix (synthetic data and fake teachers, no download)."""

import math

import numpy as np
import pytest
import torch

from specgen.config import Config
from specgen.data import N_CLASSES, FashionSplits, generalist_split, multihot
from specgen.pipeline import explore_generalist
from specgen.tracking import start_run
from specgen.trials.label_mix import (
    LabelMixConfig,
    build_train_canvases,
    child_run,
    diagnose_teacher_targets,
    explore_generalist_with_train,
    run_label_mix,
    summarize_label_mix,
)


class ConstTeacher(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.logit = math.log(p / (1 - p))

    def forward(self, x):
        return torch.full((len(x), 2), self.logit, device=x.device)


class BrightnessTeacher(torch.nn.Module):
    """Input-dependent fake teacher: probability grows with the crop's mean brightness."""

    def __init__(self, k):
        super().__init__()
        self.k = float(k)

    def forward(self, x):
        z = self.k * x.mean(dim=(1, 2, 3)) - 1.0
        return torch.stack([z, -z], dim=1)


def _data(n=300, seed=0):
    rng = np.random.RandomState(seed)

    def images(m):
        return rng.randint(0, 255, (m, 28, 28)).astype(np.uint8)

    def labels(m):
        return rng.randint(0, N_CLASSES, m)

    return FashionSplits(images(n), labels(n), images(n // 2), labels(n // 2), images(n // 2), labels(n // 2))


def _rt(tmp_path, **changes):
    cfg = Config().override(
        run_name="test-label-mix", results_root=str(tmp_path), show_plots=False, device="cpu", smoke=True, **changes
    )
    return start_run(cfg)


def test_canvases_match_pipeline_and_mix(tmp_path):
    rt, data = _rt(tmp_path), _data()
    canv = build_train_canvases(rt, data, [ConstTeacher(0.3)] * N_CLASSES)
    images, _ = generalist_split(data.tr_x, data.tr_y, rt.cfg.n_gen_train, 1)
    assert torch.equal(canv.images, images)  # same canvases as explore_generalist
    assert torch.equal(canv.labels, torch.from_numpy(multihot(canv.slots)).float())
    assert torch.allclose(canv.teacher, torch.full_like(canv.teacher, 0.3), atol=1e-6)
    derived = torch.nan_to_num(canv.crop_probs, nan=0.0).amax(dim=1)
    assert torch.allclose(derived, canv.teacher, atol=1e-7)
    assert canv.mixed(0.0)[1] is canv.teacher
    assert canv.mixed(1.0)[1] is canv.labels
    assert torch.allclose(canv.mixed(0.5)[1], 0.5 * (canv.labels + canv.teacher))
    with pytest.raises(ValueError):
        canv.mixed(1.5)


def test_diagnosis_constant_teacher(tmp_path):
    rt, data = _rt(tmp_path), _data()
    canv = build_train_canvases(rt, data, [ConstTeacher(0.3)] * N_CLASSES)
    diag = diagnose_teacher_targets(rt, canv, data)
    assert diag["consistency_max_abs"] <= 1e-6
    finite = np.isfinite(diag["confusion"])
    np.testing.assert_allclose(diag["confusion"][finite], 0.3, atol=1e-6)
    for row in diag["rows"]:
        y = canv.labels[:, row["class_id"]].double()
        expected = float(-(y * math.log(0.3) + (1 - y) * math.log(0.7)).mean())
        assert row["teacher_bce_vs_label"] == pytest.approx(expected, rel=1e-5)
        if 0 < row["prevalence_train"] < 1:
            assert row["teacher_auc"] == pytest.approx(0.5)  # all ties
            assert row["const_bce_train"] <= row["teacher_bce_vs_label"] + 1e-9  # prevalence is BCE-optimal
    assert (rt.run_dir / "reports" / "try_teacher_target_diagnosis.csv").exists()


def test_lambda_zero_reproduces_pipeline(tmp_path):
    rt, data = _rt(tmp_path), _data()
    teachers = [BrightnessTeacher(c + 1) for c in range(N_CLASSES)]
    canv = build_train_canvases(rt, data, teachers)
    ref = explore_generalist(child_run(rt, "ref"), data, teachers)
    mix = explore_generalist_with_train(child_run(rt, "mix"), data, canv.mixed(0.0))
    assert torch.equal(ref.train[0], mix.train[0])
    assert torch.equal(ref.train[1], mix.train[1])
    assert torch.equal(ref.valid[1], mix.valid[1]) and torch.equal(ref.test[1], mix.test[1])
    assert ref.paths.keys() == mix.paths.keys()
    for method in ref.paths:
        for a, b in zip(ref.paths[method], mix.paths[method], strict=True):
            np.testing.assert_allclose(a["objectives"], b["objectives"], rtol=0, atol=1e-6)


def test_label_mix_config_validation():
    with pytest.raises(ValueError):
        LabelMixConfig(lams=())
    with pytest.raises(ValueError):
        LabelMixConfig(lams=(0.0, 1.2))
    with pytest.raises(ValueError):
        LabelMixConfig(lams=(0.5, 0.501))


def test_run_label_mix_end_to_end(tmp_path):
    rt, data = _rt(tmp_path), _data()
    teachers = [BrightnessTeacher(c + 1) for c in range(N_CLASSES)]
    canv = build_train_canvases(rt, data, teachers)
    diag = diagnose_teacher_targets(rt, canv, data)
    runs = run_label_mix(rt, data, canv, LabelMixConfig(lams=(0.0, 1.0)))
    assert [r["lam"] for r in runs] == [0.0, 1.0]
    for run in runs:
        assert (run["rt"].run_dir / "reports" / "generalist_metrics.csv").exists()
        assert run["rt"].run_dir.parent == rt.run_dir
    summary = summarize_label_mix(rt, runs, diag)
    assert {r["lam"] for r in summary["rows"]} == {0.0, 1.0}
    assert len(summary["per_class"]) == 2 * N_CLASSES
    assert (rt.run_dir / "reports" / "try_label_mix_summary.csv").exists()
