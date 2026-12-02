"""End-to-end smoke runs with tiny data (GPU if available) (downloads Fashion-MNIST once into data/)."""

import json

import pytest

from specgen.config import PRESETS, MTLCIConfig
from specgen.mtl_ci import run_mtl_ci
from specgen.pipeline import run_pipeline


@pytest.mark.parametrize(
    "preset",
    ["01_fashion_cnn_full-pipeline", "02_fashion_cnn_pair-famo-mgda-front", "08_fashion_cnn_single-specialist"],
)
def test_pipeline_smoke(tmp_path, preset):
    cfg = PRESETS[preset].override(smoke=True, results_root=str(tmp_path), show_plots=False)
    out = run_pipeline(cfg)
    run_dir = out["rt"].run_dir
    meta = json.loads((run_dir / "config.json").read_text())
    assert meta["config"]["smoke"] is True and "git_commit" in meta
    assert (run_dir / "reports" / "specialists_pareto_all.csv").exists()
    if cfg.run_generalist:
        assert (run_dir / "reports" / "generalist_metrics.csv").exists()
        assert (run_dir / "checkpoints" / "generalist_best.pt").exists()


def test_mtl_ci_smoke(tmp_path):
    cfg = MTLCIConfig(smoke=True, results_root=str(tmp_path), show_plots=False)
    out = run_mtl_ci(cfg)
    assert (out["rt"].run_dir / "reports" / "ci_expand_summary.csv").exists()
    assert 0.0 <= out["ci_metrics"]["f1"] <= 1.0
