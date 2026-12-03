"""Experiment configuration.

`Config` holds every hyperparameter of the specialist -> generalist Pareto pipeline
(reference implementation: archive/nov-original/84_*). Field names are the lowercase
versions of the old notebook `CFG` keys (e.g. `CFG['MINRES_ITERS']` -> `cfg.minres_iters`).

Usage in a notebook::

    from specgen.config import PRESETS
    cfg = PRESETS["01_fashion_cnn_full-pipeline"].override(epochs=2, seed=1)

`override` raises on unknown field names, so a typo like `minres_iter=24` fails loudly
instead of being silently ignored.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Backbone = Literal["cnn", "resnet18", "resnet50"]
PairStrategy = Literal["extremes", "famo_mgda_front"]
ExpansionMethod = Literal[
    "MINRES",
    "Alfa tengah",
    "Alfa tengah + MGDA",
    "Alfa tengah + FAMO",
    "Alfa tengah efektif FAMO-MGDA + MGDA",
]


def project_root() -> Path:
    """Repo root for an editable install (the folder holding pyproject.toml), else the cwd."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").exists() else Path.cwd()


def _anchor(path: str) -> str:
    """Relative data/results paths are taken from the repo root, not the notebook's folder."""
    p = Path(path).expanduser()
    return str(p if p.is_absolute() else project_root() / p)


ALL_EXPANSIONS: tuple[ExpansionMethod, ...] = (
    "MINRES",
    "Alfa tengah",
    "Alfa tengah + MGDA",
    "Alfa tengah + FAMO",
    "Alfa tengah efektif FAMO-MGDA + MGDA",
)


@dataclass(frozen=True)
class Config:
    # --- run bookkeeping -------------------------------------------------------------
    run_name: str = "default"
    """Results go to <results_root>/<run_name>/<timestamp>/."""
    results_root: str = "results"
    """Overridden by the SPECGEN_RESULTS environment variable (e.g. a Google Drive folder)."""
    data_root: str = "data"
    device: str = "auto"
    """'auto' picks CUDA when available, otherwise CPU."""
    wandb: bool = False
    """Mirror configs, metrics, tables and figures to Weights & Biases."""
    wandb_project: str = "specgen"
    smoke: bool = False
    """Shrink data/epochs/steps for a quick end-to-end check (also via SPECGEN_SMOKE=1)."""
    show_plots: bool | None = None
    """None = show inline when running inside Jupyter; figures are always saved to the run dir."""

    # --- what to run -----------------------------------------------------------------
    classes: tuple[int, ...] = tuple(range(10))
    """Specialists to train. The generalist stage needs all 10."""
    pareto_classes: tuple[int, ...] | None = None
    """Classes that get full Pareto exploration/expansion; the rest get a plain BCE teacher.
    None = all of `classes`."""
    run_generalist: bool = True
    run_baseline: bool = True
    """Train the plain mean-BCE baseline next to PCGrad/MGDA/FAMO."""
    run_refinement: bool = True
    record_generalist_history: bool = False
    run_gradient_agreement: bool = False
    gradient_dissent_limits: tuple[int, ...] = (0,)
    """Post-Pareto selective refinement of the generalist (head-only, backbone-only, ...)."""
    run_expansion_control: bool = True
    """Continued-MGDA control with the same number of model steps as each expansion."""
    run_alternating: bool = True
    expansion_methods: tuple[ExpansionMethod, ...] = ALL_EXPANSIONS

    # --- architecture & pair selection -----------------------------------------------
    backbone_spec: Backbone = "cnn"
    backbone_gen: Backbone = "cnn"
    pair_strategy: PairStrategy = "extremes"
    """'extremes': A=min L1, B=min L2, re-selected from the archive every round (nov/84-86).
    'famo_mgda_front': adjacent FAMO/MGDA pair on the front, worse endpoint replaced by the
    new candidate each round (nov/87-98)."""

    # --- data --------------------------------------------------------------------------
    n_spec_hard: int = 2000
    n_gen_train: int = 20000
    n_gen_valid: int = 2000
    n_gen_test: int = 5000
    n_single_train: int | None = None
    """Limit clean single images for specialists (None = all 54,000). Used by smoke runs."""
    n_eval: int | None = None
    """Limit specialist valid/test images (None = all). Used by smoke runs."""

    # --- training ----------------------------------------------------------------------
    seed: int = 0
    bs: int = 128
    lr: float = 0.001
    epochs: int = 4
    alpha_window: int = 8
    progress_every: int = 100
    """Print every N batches (0 disables)."""

    # --- expansion -------------------------------------------------------------------
    steps: int = 60
    midpoint_refine_steps: int = 60
    rounds: int = 8
    target: float = 0.015
    width: float = 0.02
    patience: int = 3
    seconds: float = 180
    minres_iters: int = 24
    minres_bs: int = 8
    damp: float = 0.1
    step_size: float = 0.05

    # --- generalist refinement -------------------------------------------------------
    refine_steps: int = 120
    refine_every: int = 20
    refine_lr: float = 0.0003
    refine_heads: int = 2
    refine_k: tuple[int, ...] = (1, 2, 3)
    refine_max_degradation: float = 0.05
    refine_atol: float = 1e-6
    refine_require_all: bool = True
    diagnostic_n: int = 512

    # --- evaluation ------------------------------------------------------------------
    eval_threshold: float = 0.5
    hv_seed: int = 123
    hv_power: int = 16
    hv_exact_high_dim: bool = False
    """Exact 10-D hypervolume via pymoo (install the `hv` extra)."""
    plot_specialists: bool = True
    save_teachers: bool = True

    def override(self, **changes) -> Config:
        """Return a copy with some fields changed. Unknown names raise TypeError."""
        return dataclasses.replace(self, **changes)

    def resolved(self) -> Config:
        """Apply environment overrides and smoke shrinking; called once at run start."""
        cfg = self
        if os.environ.get("SPECGEN_RESULTS"):
            cfg = cfg.override(results_root=os.environ["SPECGEN_RESULTS"])
        cfg = cfg.override(results_root=_anchor(cfg.results_root), data_root=_anchor(cfg.data_root))
        if os.environ.get("SPECGEN_SMOKE") == "1" and not cfg.smoke:
            cfg = cfg.override(smoke=True)
        if cfg.smoke:
            cfg = cfg.override(
                run_name=cfg.run_name if cfg.run_name.endswith("-smoke") else cfg.run_name + "-smoke",
                n_spec_hard=64,
                n_gen_train=256,
                n_gen_valid=128,
                n_gen_test=128,
                n_single_train=512,
                n_eval=256,
                epochs=1,
                steps=2,
                midpoint_refine_steps=2,
                rounds=2,
                seconds=30,
                minres_iters=3,
                refine_steps=4,
                refine_every=2,
                refine_k=(1,),
                diagnostic_n=64,
                hv_power=8,
                progress_every=0,
                classes=cfg.classes if not cfg.run_generalist else tuple(range(10)),
                pareto_classes=cfg.pareto_classes if cfg.pareto_classes is not None else cfg.classes[:1],
            )
        return cfg

    @property
    def pareto_set(self) -> tuple[int, ...]:
        return self.classes if self.pareto_classes is None else self.pareto_classes


# Each preset is one experiment notebook in experiments/. The comment names the original
# notebook(s) in archive/nov-original/ that the preset re-expresses on the reference code.
_REF = Config()

PRESETS: dict[str, Config] = {
    # 84 (+85 MINRES fix, 86 extremes pair rule): full pipeline with refinement + HV eval.
    "01_fashion_cnn_full-pipeline": _REF.override(run_name="01_fashion_cnn_full-pipeline"),
    # 87: FAMO-MGDA pair on the front, alpha compared in effective-gradient scale.
    "02_fashion_cnn_pair-famo-mgda-front": _REF.override(
        run_name="02_fashion_cnn_pair-famo-mgda-front",
        pair_strategy="famo_mgda_front",
        run_refinement=False,
        run_expansion_control=False,
    ),
    # 88: ResNet-18 specialists, ResNet-50 generalist.
    "03_fashion_resnet18-resnet50": _REF.override(
        run_name="03_fashion_resnet18-resnet50",
        backbone_spec="resnet18",
        backbone_gen="resnet50",
        bs=64,
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        run_refinement=False,
        run_expansion_control=False,
        expansion_methods=ALL_EXPANSIONS[:4],
    ),
    # 89: light CNN, midpoint + MGDA/FAMO refinement, no generalist refinement stage.
    "04_fashion_cnn_midpoint-refinement": _REF.override(
        run_name="04_fashion_cnn_midpoint-refinement",
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        run_refinement=False,
        run_expansion_control=False,
        expansion_methods=ALL_EXPANSIONS[:4],
    ),
    # 90: CNN, MINRES + plain midpoint only.
    "05_fashion_cnn_minres-midpoint": _REF.override(
        run_name="05_fashion_cnn_minres-midpoint",
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        run_refinement=False,
        run_expansion_control=False,
        expansion_methods=("MINRES", "Alfa tengah"),
    ),
    # 91, 92: ResNet-18 specialists and generalist, MINRES + midpoint.
    "06_fashion_resnet18_minres-midpoint": _REF.override(
        run_name="06_fashion_resnet18_minres-midpoint",
        backbone_spec="resnet18",
        backbone_gen="resnet18",
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        run_refinement=False,
        run_expansion_control=False,
        expansion_methods=("MINRES", "Alfa tengah"),
    ),
    # 94, 96: Pareto study on one class (Sandal), plain teachers for the rest, then generalist.
    "07_fashion_cnn_single-pareto-class-to-generalist": _REF.override(
        run_name="07_fashion_cnn_single-pareto-class-to-generalist",
        pareto_classes=(5,),
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        run_refinement=False,
        run_expansion_control=False,
        expansion_methods=("MINRES", "Alfa tengah"),
    ),
    # 95, 97 (98 was a duplicate of 97): Pareto study on one specialist only.
    "08_fashion_cnn_single-specialist": _REF.override(
        run_name="08_fashion_cnn_single-specialist",
        classes=(5,),
        run_generalist=False,
        target=0.15,
        pair_strategy="famo_mgda_front",
        run_baseline=False,
        expansion_methods=("MINRES", "Alfa tengah"),
    ),
}


@dataclass(frozen=True)
class MTLCIConfig:
    """Config for the nov/99 path: binary ResNet teachers -> MTLNet with CI-based expand."""

    run_name: str = "09_fashion_mtl-ci-expand"
    results_root: str = "results"
    data_root: str = "data"
    device: str = "auto"
    wandb: bool = False
    wandb_project: str = "specgen"
    smoke: bool = False
    show_plots: bool | None = None

    n_train_multi: int = 20000
    n_val_multi: int = 2000
    n_test_multi: int = 5000
    n_spec_hard: int = 20000
    n_single_train: int | None = None
    n_single_test: int | None = None
    """Limit single test images for the specialist check (None = all 10,000)."""
    bs: int = 128
    lr: float = 1e-3
    spec_epochs: int = 3
    gen_epochs: int = 6
    spec_arch: Literal["resnet18", "resnet50"] = "resnet18"
    gen_arch: Literal["resnet18", "resnet50"] = "resnet50"
    w_neg: float = 0.1
    w_pos: float = 0.9
    prior_correct: bool = True
    method: Literal["ls", "pcgrad", "mgda", "famo"] = "ls"
    dropout: float = 0.2
    ci_z: float = 1.96
    n0: int = 8
    max_rounds: int = 4
    seed: int = 0
    classes: tuple[int, ...] = field(default_factory=lambda: tuple(range(10)))

    def override(self, **changes) -> MTLCIConfig:
        return dataclasses.replace(self, **changes)

    def resolved(self) -> MTLCIConfig:
        cfg = self
        if os.environ.get("SPECGEN_RESULTS"):
            cfg = cfg.override(results_root=os.environ["SPECGEN_RESULTS"])
        cfg = cfg.override(results_root=_anchor(cfg.results_root), data_root=_anchor(cfg.data_root))
        if os.environ.get("SPECGEN_SMOKE") == "1" and not cfg.smoke:
            cfg = cfg.override(smoke=True)
        if cfg.smoke:
            cfg = cfg.override(
                run_name=cfg.run_name if cfg.run_name.endswith("-smoke") else cfg.run_name + "-smoke",
                n_train_multi=256,
                n_val_multi=64,
                n_test_multi=64,
                n_spec_hard=64,
                n_single_train=256,
                n_single_test=256,
                spec_epochs=1,
                gen_epochs=1,
                n0=2,
                max_rounds=1,
                spec_arch="resnet18",
                gen_arch="resnet18",
            )
        return cfg
