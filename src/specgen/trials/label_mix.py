"""try/03 · Is the teacher target the reason weak heads (Coat) cannot improve?

Two parts, both on the exact training canvases that `pipeline.explore_generalist` builds
(same seeds), so nothing in the main pipeline changes:

1. `diagnose_teacher_targets` compares the teacher soft target (max over crops) with the true
   multi-hot label of every training canvas, per class:
   - BCE of the target itself against the label: the true-label loss a generalist gets if it
     copies the teacher perfectly, next to the constant-prediction (prevalence) baseline;
   - AUC, mean target when the class is present / absent, false-positive rate;
   - a crop-level confusion matrix: mean probability of teacher c on crops of true class k
     (which garment makes teacher c fire).
2. `run_label_mix` runs the same generalist pipeline (exploration -> expansion -> refinement ->
   Safe top-down -> evaluation) once per lambda, trained on

       target = lambda * label + (1 - lambda) * teacher.

   lambda = 0 is exactly experiments/01 (the identical target tensor), lambda = 1 is plain
   supervised training without the teacher. Every lambda uses the same teachers, canvases,
   initial weights and seed, so the target is the only difference. Each lambda writes its full
   report set into its own sub-folder `<run>/lam_<lambda>/`.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass

import numpy as np
import torch

from ..data import (
    CLASS_NAMES,
    N_CLASSES,
    FashionSplits,
    crop_pad,
    generalist_split,
    make_multi_flexible,
    multihot,
    prep,
)
from ..losses import evaluate
from ..metrics import _binary_ranking_metrics, classification_metrics
from ..models import Generalist
from ..pareto.expand import choose_pair
from ..pareto.explore import checkpoint, explore, set_seed, train_standard_baseline
from ..pareto.refine import model_from_point
from ..pipeline import (
    EXPLORATION_METHODS,
    GeneralistRun,
    _record_history,
    evaluate_generalist,
    expand_generalist,
    refine_generalist,
    teacher_targets,
)
from ..plotting import plot_exploration, plot_generalist_objectives
from ..tracking import RunContext, _jsonable
from .safe_refine import SafeRefineConfig, safe_topdown_refine

# Seeds used by pipeline.explore_generalist for the train / valid / test canvases.
TRAIN_SEED, VALID_SEED, TEST_SEED = 1, 2, 3
EPS = 1e-6


# =========================================================================================
# Training canvases with both targets
# =========================================================================================


@dataclass
class TrainCanvases:
    """The generalist training canvases with the teacher target AND the true label."""

    images: torch.Tensor  # uint8 (N, 56, 56), identical to explore_generalist's train images
    labels: torch.Tensor  # float (N, 10) true multi-hot label
    teacher: torch.Tensor  # float (N, 10) == pipeline.teacher_targets (max over crops)
    slots: np.ndarray  # (N, K_MAX) true class id per slot, -1 = empty
    crop_probs: torch.Tensor  # float (N, K_MAX, 10) teacher probability per crop, NaN = empty slot

    def mixed(self, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Train split (images, lam * label + (1 - lam) * teacher)."""
        lam = float(lam)
        if not 0.0 <= lam <= 1.0:
            raise ValueError(f"lambda harus di [0, 1], bukan {lam}")
        if lam == 0.0:
            target = self.teacher  # exactly the experiments/01 target
        elif lam == 1.0:
            target = self.labels
        else:
            target = lam * self.labels + (1.0 - lam) * self.teacher
        return self.images, target


def _teacher_list(teachers):
    return [teachers[c] for c in range(N_CLASSES)] if isinstance(teachers, dict) else list(teachers)


@torch.no_grad()
def crop_probabilities(rt, images, positions, teachers) -> torch.Tensor:
    """Teacher probability per filled crop, (N, K_MAX, 10); same crops/batches as teacher_targets."""
    teachers = _teacher_list(teachers)
    out = torch.full((len(images), positions.shape[1], len(teachers)), float("nan"))
    for slot in range(positions.shape[1]):
        rows = np.flatnonzero(positions[:, slot, 0] >= 0)
        crops = crop_pad(images, positions, slot)
        for start in range(0, len(rows), rt.cfg.bs):
            ids = torch.from_numpy(rows[start : start + rt.cfg.bs])
            x = prep(torch.from_numpy(crops[ids.numpy()]).to(rt.device))
            out[ids, slot] = torch.stack([t(x)[:, 0].sigmoid() for t in teachers], dim=1).float().cpu()
    return out


def build_train_canvases(rt, data: FashionSplits, teachers) -> TrainCanvases:
    """Rebuild explore_generalist's training canvases and keep teacher target + true label."""
    cfg = rt.cfg
    if len(teachers) != N_CLASSES:
        raise ValueError("Butuh 10 teacher (cfg.classes harus semua kelas).")
    canvas, slots, positions = make_multi_flexible(data.tr_x, data.tr_y, cfg.n_gen_train, seed=TRAIN_SEED)
    teacher = teacher_targets(rt, canvas, positions, teachers)
    crops = crop_probabilities(rt, canvas, positions, teachers)
    labels = torch.from_numpy(multihot(slots)).float()
    return TrainCanvases(torch.from_numpy(canvas), labels, teacher, slots, crops)


# =========================================================================================
# Part 1: diagnosis of the teacher target
# =========================================================================================


def _bce(q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise BCE of probability q against target y (generalist head loss for this q)."""
    q = q.double().clamp(EPS, 1 - EPS)
    y = y.double()
    return -(y * q.log() + (1 - y) * (1 - q).log())


def _mean_or_nan(t: torch.Tensor) -> float:
    return float(t.double().mean()) if t.numel() else float("nan")


@torch.no_grad()
def diagnose_teacher_targets(rt, canv: TrainCanvases, data: FashionSplits) -> dict:
    """Per-class comparison of the teacher target with the true label on the training canvases.

    For one head with prediction q the generalist loss is BCE(q, y) (both logits give the same
    value), so `teacher_bce_vs_label` is the true-label loss of a generalist that copies the
    teacher perfectly, and `const_bce_*` is the loss of always predicting the train prevalence.
    """
    cfg = rt.cfg
    _, valid_labels = generalist_split(data.val_x, data.val_y, cfg.n_gen_valid, VALID_SEED)
    y, q = canv.labels, canv.teacher

    # The crop-level numbers describe the same target only if max over crops reproduces it.
    derived = torch.nan_to_num(canv.crop_probs, nan=0.0).amax(dim=1).clamp_min(0.0)
    consistency = float((derived - q).abs().max()) if len(q) else 0.0

    confusion = np.full((N_CLASSES, N_CLASSES), np.nan)  # [teacher c, true class of crop k]
    crop_counts = np.zeros(N_CLASSES, dtype=int)
    for k in range(N_CLASSES):
        mask = torch.from_numpy(canv.slots == k)
        crop_counts[k] = int(mask.sum())
        if crop_counts[k]:
            confusion[:, k] = canv.crop_probs[mask].double().mean(0).numpy()

    rows = []
    for c in range(N_CLASSES):
        yc, qc = y[:, c], q[:, c]
        present, absent = yc > 0.5, yc < 0.5
        prevalence = float(yc.double().mean())
        const_train = _mean_or_nan(_bce(torch.full_like(qc, prevalence), yc))
        yv = valid_labels[:, c]
        const_valid = _mean_or_nan(_bce(torch.full_like(yv, prevalence), yv))
        teacher_bce = _mean_or_nan(_bce(qc, yc))
        auc, ap = _binary_ranking_metrics(present.numpy(), qc.double().numpy())
        other = torch.from_numpy((canv.slots != c) & (canv.slots >= 0))
        crop_other = _mean_or_nan(canv.crop_probs[other][:, c])
        target_absent = _mean_or_nan(qc[absent])
        off = [(k, confusion[c, k]) for k in range(N_CLASSES) if k != c and np.isfinite(confusion[c, k])]
        top_k, top_p = max(off, key=lambda kv: kv[1]) if off else (None, float("nan"))
        rows.append(
            dict(
                class_id=c,
                class_name=CLASS_NAMES[c],
                prevalence_train=prevalence,
                prevalence_valid=_mean_or_nan(yv),
                const_bce_train=const_train,
                const_bce_valid=const_valid,
                teacher_bce_vs_label=teacher_bce,
                teacher_minus_const=teacher_bce - const_train,
                teacher_worse_than_const=bool(teacher_bce > const_train),
                teacher_auc=auc,
                teacher_ap=ap,
                target_if_present=_mean_or_nan(qc[present]),
                target_if_absent=target_absent,
                fp_rate=_mean_or_nan((qc[absent] >= 0.5).double()),
                fn_rate=_mean_or_nan((qc[present] < 0.5).double()),
                crop_prob_own_class=float(confusion[c, c]),
                crop_prob_other_class=crop_other,
                max_amplification=target_absent / crop_other if crop_other > 0 else float("nan"),
                top_confuser=CLASS_NAMES[top_k] if top_k is not None else "",
                top_confuser_prob=float(top_p),
            )
        )

    diag = dict(
        rows=rows,
        confusion=confusion,
        crop_counts=crop_counts.tolist(),
        consistency_max_abs=consistency,
        n_canvases=len(q),
        classes_teacher_worse_than_const=[r["class_name"] for r in rows if r["teacher_worse_than_const"]],
        mean_const_bce_train=float(np.mean([r["const_bce_train"] for r in rows])),
        mean_teacher_bce_vs_label=float(np.mean([r["teacher_bce_vs_label"] for r in rows])),
    )
    rt.save_rows("try_teacher_target_diagnosis.csv", rows)
    rt.save_rows(
        "try_teacher_crop_confusion.csv",
        [
            dict(teacher=CLASS_NAMES[c], **{CLASS_NAMES[k]: float(confusion[c, k]) for k in range(N_CLASSES)})
            for c in range(N_CLASSES)
        ],
    )
    rt.save_json("try_teacher_target_diagnosis.json", {**diag, "confusion": confusion.tolist()})
    _print_diagnosis(diag)
    return diag


def _print_diagnosis(diag):
    print(f"Kanvas training: {diag['n_canvases']} | cek konsistensi max-over-crop vs target: "
          f"{diag['consistency_max_abs']:.2e} (harus ~0)")
    print(
        f"\n{'Kelas':12s} {'prev':>5s} {'konstan':>8s} {'teacher':>8s} {'selisih':>8s} {'AUC':>6s} "
        f"{'t|ada':>6s} {'t|tidak':>7s} {'FP%':>6s} {'xmax':>5s}  pengacau utama (prob crop)"
    )
    for r in diag["rows"]:
        flag = "  <-- lebih buruk dari konstan" if r["teacher_worse_than_const"] else ""
        print(
            f"{r['class_name']:12s} {r['prevalence_train']:5.3f} {r['const_bce_train']:8.4f} "
            f"{r['teacher_bce_vs_label']:8.4f} {r['teacher_minus_const']:+8.4f} {r['teacher_auc']:6.3f} "
            f"{r['target_if_present']:6.3f} {r['target_if_absent']:7.3f} {100 * r['fp_rate']:6.1f} "
            f"{r['max_amplification']:5.2f}  {r['top_confuser']} ({r['top_confuser_prob']:.3f}){flag}"
        )
    print(
        f"\nRata-rata: konstan {diag['mean_const_bce_train']:.4f} | teacher vs label "
        f"{diag['mean_teacher_bce_vs_label']:.4f} | kelas dengan target teacher lebih buruk dari konstan: "
        f"{diag['classes_teacher_worse_than_const'] or 'tidak ada'}"
    )
    print("konstan/teacher = BCE terhadap label asli di kanvas training; t|ada, t|tidak = rata-rata target "
          "teacher saat kelas ada/tidak ada; xmax = target saat tidak ada / prob crop kelas lain (efek max).")


def plot_teacher_diagnosis(rt, diag) -> None:
    """Left: true-label BCE of the teacher target vs constant baseline. Right: crop confusion."""
    import matplotlib.pyplot as plt

    rows, conf = diag["rows"], np.asarray(diag["confusion"], dtype=float)
    x = np.arange(N_CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    ax = axes[0]
    ax.bar(x - 0.2, [r["const_bce_train"] for r in rows], 0.4, label="Tebakan konstan (prevalensi)")
    ax.bar(x + 0.2, [r["teacher_bce_vs_label"] for r in rows], 0.4, label="Target teacher (max crop)")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    ax.set(ylabel="BCE terhadap label asli (kanvas train)", title="Apakah meniru teacher lebih baik dari konstan?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    im = axes[1].imshow(conf, cmap="viridis", vmin=0, vmax=1)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if np.isfinite(conf[i, j]):
                axes[1].text(j, i, f"{conf[i, j]:.2f}", ha="center", va="center", fontsize=7,
                             color="w" if conf[i, j] < 0.5 else "k")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(CLASS_NAMES)
    axes[1].set(xlabel="Kelas asli crop", ylabel="Teacher", title="Rata-rata probabilitas teacher per crop")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    plt.tight_layout()
    rt.save_figure(fig, "try_teacher_diagnosis")


# =========================================================================================
# Part 2: generalist trained on mixed targets
# =========================================================================================


@dataclass(frozen=True)
class LabelMixConfig:
    """Settings for the mixed-target runs.

    lams: lambda values; target = lambda * label + (1 - lambda) * teacher.
    safe_refine: also run Safe top-down (try/01) inside every lambda run.
    """

    lams: tuple[float, ...] = (0.0, 0.5, 1.0)
    safe_refine: bool = True

    def __post_init__(self):
        if not self.lams:
            raise ValueError("lams tidak boleh kosong")
        if any(not 0.0 <= float(v) <= 1.0 for v in self.lams):
            raise ValueError(f"Semua lambda harus di [0, 1]: {self.lams}")
        names = [lam_label(v) for v in self.lams]
        if len(set(names)) != len(names):
            raise ValueError(f"Lambda duplikat setelah dibulatkan 2 desimal: {self.lams}")

    def override(self, **changes) -> LabelMixConfig:
        return dataclasses.replace(self, **changes)


def lam_label(lam: float) -> str:
    return f"lam_{float(lam):.2f}"


def child_run(rt: RunContext, name: str) -> RunContext:
    """A RunContext writing into <run_dir>/<name>/ with the same config and device (no W&B)."""
    run_dir = rt.run_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(config=dataclasses.asdict(rt.cfg), parent_run=str(rt.run_dir), child=name)
    (run_dir / "config.json").write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")
    return RunContext(cfg=rt.cfg, device=rt.device, run_dir=run_dir, show_plots=rt.show_plots)


def explore_generalist_with_train(rt, data: FashionSplits, train) -> GeneralistRun:
    """pipeline.explore_generalist with a given train split (images, target) instead of teacher targets.

    Same valid/test canvases, same seed, initial weights, baseline and PCGrad/MGDA/FAMO exploration.
    """
    cfg = rt.cfg
    images, target = train
    if target.shape != (len(images), N_CLASSES):
        raise ValueError(f"Target train harus (N, {N_CLASSES}), bukan {tuple(target.shape)}")
    valid = generalist_split(data.val_x, data.val_y, cfg.n_gen_valid, VALID_SEED)
    test = generalist_split(data.te_x, data.te_y, cfg.n_gen_test, TEST_SEED)

    set_seed(cfg.seed)
    initial = Generalist(cfg.backbone_gen).to(rt.device)
    start = checkpoint(rt, initial, "Awal", valid)
    assert start["objectives"].shape == (N_CLASSES,)
    gen = GeneralistRun(train, valid, test, initial, start)
    _record_history(rt, gen, "Awal", "Awal", [start])
    if cfg.run_baseline:
        gen.baseline, gen.costs["Baseline"] = rt.timed(train_standard_baseline, rt, initial, train, valid)
        _record_history(rt, gen, "Baseline", "Baseline", gen.baseline, cost=gen.costs["Baseline"])
    for m in EXPLORATION_METHODS:
        gen.paths[m], gen.costs[m] = rt.timed(explore, rt, initial, m, train, valid)
        _record_history(rt, gen, "Exploration", m, gen.paths[m], cost=gen.costs[m])
    plot_exploration(rt, start, gen.paths)
    plot_generalist_objectives(rt, gen.paths)

    gen.pool = [p for path in gen.paths.values() for p in path]
    gen.pair, gen.pair_type = choose_pair(rt, gen.pool)
    print("Pasangan generalis:", [p["name"] for p in gen.pair] if gen.pair else None, "|", gen.pair_type)
    return gen


def run_label_mix(rt, data: FashionSplits, canv: TrainCanvases, mcfg: LabelMixConfig | None = None,
                  scfg: SafeRefineConfig | None = None) -> list[dict]:
    """Full generalist pipeline once per lambda, each in its own sub-folder of the run."""
    mcfg = mcfg or LabelMixConfig()
    runs = []
    for lam in mcfg.lams:
        name = lam_label(lam)
        print(f"\n{'=' * 26} λ = {float(lam):.2f}  ({name}) {'=' * 26}", flush=True)
        child = child_run(rt, name)
        gen = explore_generalist_with_train(child, data, canv.mixed(lam))
        expand_generalist(child, gen)
        refine_generalist(child, gen)
        safe = safe_topdown_refine(child, gen, scfg) if mcfg.safe_refine else None
        winner, comparison = evaluate_generalist(child, gen)
        print("Laporan λ ini:", child.run_dir)
        runs.append(dict(lam=float(lam), name=name, rt=child, gen=gen, winner=winner, comparison=comparison, safe=safe))
    return runs


def _point_metrics(rt, gen, point):
    model = model_from_point(gen.initial, point)
    test_objectives, _ = evaluate(rt, model, gen.test, return_components=True)
    vm = classification_metrics(rt, model, gen.valid)
    tm = classification_metrics(rt, model, gen.test)
    return np.asarray(point["objectives"], dtype=float), np.asarray(test_objectives, dtype=float), vm, tm


def summarize_label_mix(rt, runs: list[dict], diag: dict | None = None) -> dict:
    """One row per lambda (selected generalist, plus Safe top-down if it improved), per-class table."""
    rows, per_class = [], []
    for run in runs:
        child, gen = run["rt"], run["gen"]
        points = [("terpilih", run["winner"])]
        safe = run.get("safe")
        if safe is not None and safe["best"] is not None:
            points.append((safe["name"], safe["best"]))
        for kind, point in points:
            val, test, vm, tm = _point_metrics(child, gen, point)
            rows.append(
                dict(
                    lam=run["lam"],
                    kind=kind,
                    checkpoint=point["name"],
                    valid_mean=float(val.mean()),
                    valid_max=float(val.max()),
                    worst_head_valid=CLASS_NAMES[int(val.argmax())],
                    test_mean=float(test.mean()),
                    test_max=float(test.max()),
                    worst_head_test=CLASS_NAMES[int(test.argmax())],
                    valid_auc=vm["roc_auc"],
                    test_auc=tm["roc_auc"],
                    test_f1_micro=tm["f1_micro"],
                    test_f1_macro=tm["f1_macro"],
                    test_precision=tm["precision_micro"],
                    test_recall=tm["recall_micro"],
                    test_hamming=tm["accuracy"],
                )
            )
            if kind != "terpilih":
                continue
            for c in range(N_CLASSES):
                d = diag["rows"][c] if diag else {}
                per_class.append(
                    dict(
                        lam=run["lam"],
                        class_id=c,
                        class_name=CLASS_NAMES[c],
                        valid_bce=float(val[c]),
                        test_bce=float(test[c]),
                        valid_auc=vm["per_class"][c]["roc_auc"],
                        test_auc=tm["per_class"][c]["roc_auc"],
                        test_f1=tm["per_class"][c]["f1"],
                        const_bce_valid=d.get("const_bce_valid"),
                        teacher_bce_vs_label=d.get("teacher_bce_vs_label"),
                    )
                )
    rt.save_rows("try_label_mix_summary.csv", rows)
    rt.save_rows("try_label_mix_per_class.csv", per_class)
    summary = dict(rows=rows, per_class=per_class)
    _print_summary(summary, diag)
    return summary


def _print_summary(summary, diag):
    print(
        f"{'λ':>5s} {'model':22s} {'checkpoint':24s} {'mean val':>8s} {'max val':>8s} {'mean test':>9s} "
        f"{'max test':>8s} {'AUC test':>8s} {'F1 mak':>7s} {'F1 mik':>7s}  head terburuk (val)"
    )
    for r in summary["rows"]:
        print(
            f"{r['lam']:5.2f} {r['kind'][:22]:22s} {str(r['checkpoint'])[:24]:24s} {r['valid_mean']:8.4f} "
            f"{r['valid_max']:8.4f} {r['test_mean']:9.4f} {r['test_max']:8.4f} {r['test_auc']:8.4f} "
            f"{r['test_f1_macro']:7.4f} {r['test_f1_micro']:7.4f}  {r['worst_head_valid']}"
        )
    if diag:
        const = [r["const_bce_valid"] for r in diag["rows"]]
        print(f"{'':5s} {'tebakan konstan':22s} {'':24s} {np.mean(const):8.4f} {np.max(const):8.4f}")

    lams = sorted({r["lam"] for r in summary["per_class"]})
    if not lams:
        return
    print("\nBCE validasi per kelas (generalist terpilih tiap λ)")
    head = " ".join(f"{'λ=' + format(v, '.2f'):>8s}" for v in lams)
    extra = f" {'konstan':>8s} {'teacher':>8s}" if diag else ""
    print(f"{'Kelas':12s} {head}{extra}")
    for c in range(N_CLASSES):
        vals = {r["lam"]: r["valid_bce"] for r in summary["per_class"] if r["class_id"] == c}
        line = " ".join(f"{vals[v]:8.4f}" for v in lams)
        if diag:
            d = diag["rows"][c]
            line += f" {d['const_bce_valid']:8.4f} {d['teacher_bce_vs_label']:8.4f}"
        print(f"{CLASS_NAMES[c]:12s} {line}")
    print("teacher = BCE target teacher vs label asli di kanvas train (batas jika generalist meniru teacher).")


def plot_label_mix(rt, summary, diag: dict | None = None) -> None:
    """Per-class validation BCE per lambda, mean/max BCE vs lambda, AUC/F1 vs lambda."""
    import matplotlib.pyplot as plt

    per_class = summary["per_class"]
    winners = sorted((r for r in summary["rows"] if r["kind"] == "terpilih"), key=lambda r: r["lam"])
    if not winners:
        return
    lams = [r["lam"] for r in winners]
    x = np.arange(N_CLASSES)
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
    for lam in lams:
        vals = [r["valid_bce"] for r in sorted(per_class, key=lambda r: r["class_id"]) if r["lam"] == lam]
        axes[0].plot(x, vals, "o-", label=f"λ={lam:.2f}")
    if diag:
        axes[0].plot(x, [r["const_bce_valid"] for r in diag["rows"]], "k--", label="Tebakan konstan")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    axes[0].set(ylabel="BCE validasi", title="Per kelas (generalist terpilih)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    for key, style in (("valid_mean", "o-"), ("valid_max", "o--"), ("test_mean", "s-"), ("test_max", "s--")):
        axes[1].plot(lams, [r[key] for r in winners], style, label=key)
    if diag:
        axes[1].axhline(float(np.mean([r["const_bce_valid"] for r in diag["rows"]])), color="k", ls=":",
                        lw=1, label="konstan (mean val)")
    axes[1].set(xlabel="λ (bobot label asli)", ylabel="BCE", title="Mean / max BCE vs λ")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    for key in ("test_auc", "test_f1_macro", "test_f1_micro"):
        axes[2].plot(lams, [r[key] for r in winners], "o-", label=key)
    axes[2].set(xlabel="λ (bobot label asli)", title="Metrik tanpa kalibrasi (test)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)
    plt.tight_layout()
    rt.save_figure(fig, "try_label_mix")


__all__ = [
    "LabelMixConfig",
    "TrainCanvases",
    "build_train_canvases",
    "child_run",
    "crop_probabilities",
    "diagnose_teacher_targets",
    "explore_generalist_with_train",
    "lam_label",
    "plot_label_mix",
    "plot_teacher_diagnosis",
    "run_label_mix",
    "summarize_label_mix",
]
