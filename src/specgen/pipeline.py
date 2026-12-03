"""End-to-end pipeline: 10 specialists (teachers) -> soft targets -> 10-objective generalist.

Stages (each callable on its own from a notebook):

    rt = start_run(cfg)
    data = load_data(rt)
    teachers, summaries = train_specialists(rt, data)
    gen = explore_generalist(rt, data, teachers)
    expand_generalist(rt, gen)
    refine_generalist(rt, gen)          # optional (cfg.run_refinement)
    evaluate_generalist(rt, gen)

or simply `run_pipeline(cfg)`.
"""

from __future__ import annotations

import gc
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import ALL_EXPANSIONS, Config
from .data import (
    CLASS_NAMES,
    N_CLASSES,
    FashionSplits,
    crop_pad,
    generalist_split,
    load_fashion,
    prep,
    specialist_splits,
)
from .losses import evaluate
from .metrics import classification_metrics, evaluate_method_groups, print_comparison, save_metrics_reports
from .models import Generalist, Specialist
from .pareto.agreement import refine_agreement
from .pareto.evaluator import report_pareto, sum_cost
from .pareto.expand import choose_pair, timed_expand
from .pareto.explore import alpha_for_comparison, checkpoint, dominates, explore, set_seed, train_standard_baseline
from .pareto.refine import backbone_diagnostics, loss_changes, model_from_point, run_refinement, select_refinement
from .plotting import (
    plot_expansion,
    plot_exploration,
    plot_generalist_objectives,
    plot_generalist_winner,
    plot_pareto_quality,
    plot_refinement_heads,
)
from .tracking import RunContext, start_run

EXPLORATION_METHODS = ("PCGrad", "MGDA", "FAMO")


def _front(points):
    return [p for p in points if not any(dominates(q, p) for q in points if q is not p)]


def _expansion_order(cfg):
    return [m for m in ALL_EXPANSIONS if m in cfg.expansion_methods]


def load_data(rt: RunContext) -> FashionSplits:
    set_seed(rt.cfg.seed)
    return load_fashion(rt.cfg.data_root, rt.cfg.seed)


# =========================================================================================
# Specialists
# =========================================================================================


def _save_teacher(rt, class_id, winner, arch):
    torch.save(
        {
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "method": winner["name"],
            "valid_xy": winner["xy"].tolist(),
            "score": winner["score"],
            "alpha": None if winner["alpha"] is None else winner["alpha"].tolist(),
            "alpha_effective": None if alpha_for_comparison(winner) is None else alpha_for_comparison(winner).tolist(),
            "state_dict": winner["state"],
            "architecture": f"Specialist-{arch}",
        },
        rt.path("checkpoints", f"teacher_{class_id:02d}.pt"),
    )


def run_specialist_class(rt, class_id, train, valid, test):
    """Baseline + PCGrad/MGDA/FAMO exploration + expansion + metrics for one class.

    Classes outside cfg.pareto_set only get the plain BCE baseline as their teacher.
    Returns (teacher model, summary dict).
    """
    cfg = rt.cfg
    pareto = class_id in cfg.pareto_set
    set_seed(cfg.seed + class_id)
    initial = Specialist(cfg.backbone_spec).to(rt.device)
    start = checkpoint(rt, initial, "Awal", valid, class_id=class_id)
    costs = {}
    baseline_path = []
    if cfg.run_baseline or not pareto:
        baseline_path, costs["Baseline"] = rt.timed(
            train_standard_baseline, rt, initial, train, valid, class_id=class_id
        )
    if not pareto:
        winner = min(baseline_path, key=lambda p: p["score"])
        teacher = deepcopy(initial)
        teacher.load_state_dict(winner["state"])
        teacher.eval().requires_grad_(False)
        if cfg.save_teachers:
            _save_teacher(rt, class_id, winner, cfg.backbone_spec)
        summary = dict(
            class_id=class_id,
            class_name=CLASS_NAMES[class_id],
            selected_method=winner["name"],
            selected_valid=winner["xy"].tolist(),
            selected_score=winner["score"],
            selected_test=evaluate(rt, teacher, test, class_id=class_id).tolist(),
            pareto_metrics=[],
            metrics_comparison=[],
            expansion={},
            pareto_front_counts={},
        )
        return teacher, summary

    paths = {}
    for method in EXPLORATION_METHODS:
        paths[method], costs[method] = rt.timed(explore, rt, initial, method, train, valid, class_id=class_id)
    pool = [p for history in paths.values() for p in history]
    pair, _ = choose_pair(rt, pool, class_id)
    pair_type = "tidak tersedia"
    if pair is not None:
        front = _front(pool)
        is_pareto = all(any(p is q for q in front) for p in pair)
        pair_type = "dua titik front kandidat" if is_pareto else "fallback (tidak menjamin Pareto)"
        print("Pasangan:", [p["name"] for p in pair], "|", pair_type)
    else:
        print("Tidak ada pasangan; expansion midpoint tidak dapat menghasilkan kandidat.")

    results = {"Tanpa expand": ([], 0.0, "Baseline exploration")}
    for name in _expansion_order(cfg):
        print(f"  Ekspansi {name} untuk {CLASS_NAMES[class_id]} ...", flush=True)
        results[name], costs["Expansion " + name] = timed_expand(
            rt, pair, name, initial, pool, train, valid, class_id=class_id
        )

    if cfg.plot_specialists:
        plot_exploration(rt, start, paths, class_id)
        plot_expansion(rt, pool, pair, results, class_id)

    candidates = pool + [p for extra, _, _ in results.values() for p in extra]
    pareto_front = _front(candidates)
    print("Kandidat nondominated terhadap pool validasi:")
    for name, (extra, _, _) in results.items():
        if name != "Tanpa expand":
            print(f"  {name}: {sum(any(p is q for q in pareto_front) for p in extra)}/{len(extra)} di front")

    pareto_rows, _ = report_pareto(rt, f"specialist_{class_id:02d}", baseline_path, paths, pool, results, costs)
    groups = [("Tanpa exploration/expansion", baseline_path, "Baseline"), ("Exploration terbaik", pool, "Exploration")]
    groups += [(f"Exploration {m}", h, "Exploration") for m, h in paths.items()]
    groups += [(f"Expansion {n}", extra, "Expansion") for n, (extra, _, _) in results.items() if n != "Tanpa expand"]
    comparison = evaluate_method_groups(
        rt,
        initial,
        groups,
        valid,
        test,
        class_id=class_id,
        unavailable_reasons={f"Expansion {n}": reason for n, (_, _, reason) in results.items()}
        | {"Tanpa exploration/expansion": "Baseline tidak dijalankan (run_baseline=False)"},
    )
    print_comparison(comparison, title=f"SPECIALIST {class_id}: {CLASS_NAMES[class_id]}")

    winner = min(candidates, key=lambda p: p["score"])
    teacher = deepcopy(initial)
    teacher.load_state_dict(winner["state"])
    teacher.eval()
    teacher.requires_grad_(False)
    test_xy = evaluate(rt, teacher, test, class_id=class_id)
    if cfg.save_teachers:
        _save_teacher(rt, class_id, winner, cfg.backbone_spec)

    summary = {
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "initial_valid": start["xy"].tolist(),
        "selected_method": winner["name"],
        "selected_valid": winner["xy"].tolist(),
        "selected_score": winner["score"],
        "selected_test": test_xy.tolist(),
        "pair_type": pair_type,
        "metrics_comparison": comparison,
        "pareto_metrics": pareto_rows,
        "pareto_front_counts": {
            n: sum(any(p is q for q in pareto_front) for p in extra) for n, (extra, _, _) in results.items()
        },
        "exploration": {
            m: [
                {
                    "epoch": i,
                    "xy": p["xy"].tolist(),
                    "alpha": None if p["alpha"] is None else p["alpha"].tolist(),
                    "alpha_effective": None if p["alpha_effective"] is None else p["alpha_effective"].tolist(),
                }
                for i, p in enumerate(h, 1)
            ]
            for m, h in paths.items()
        },
        "expansion": {
            m: {"rounds": len(extra), "seconds": seconds, "reason": reason, "xy": [p["xy"].tolist() for p in extra]}
            for m, (extra, seconds, reason) in results.items()
        },
    }
    del initial, start, baseline_path, paths, pool, pair, results, candidates, winner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return teacher, summary


def train_specialists(rt, data: FashionSplits):
    """Train cfg.classes specialists; write specialists_pareto_all.csv and specialists_metrics.*."""
    cfg = rt.cfg
    train, valid, test = specialist_splits(data, cfg.n_spec_hard, cfg.n_single_train, cfg.n_eval)
    teachers, summaries = {}, []
    for class_id in cfg.classes:
        print(f"\n===== {class_id}/9: {CLASS_NAMES[class_id]} =====")
        teacher, summary = run_specialist_class(rt, class_id, train, valid, test)
        teachers[class_id] = teacher
        summaries.append(summary)
        print(
            "TERPILIH:",
            summary["selected_method"],
            "| valid:",
            np.round(summary["selected_valid"], 4),
            "| test:",
            np.round(summary["selected_test"], 4),
        )
        rt.log({f"specialist/{class_id:02d}/selected_score": summary["selected_score"]})

    # HV per kelas memakai skala lokal; jangan bandingkan HV lintas kelas.
    rt.save_rows(
        "specialists_pareto_all.csv",
        [dict(class_id=s["class_id"], class_name=s["class_name"], **r) for s in summaries for r in s["pareto_metrics"]],
    )
    print("Kelas | Teacher terpilih | valid minimax | metode expansion: jumlah ronde / front")
    for s in summaries:
        counts = s["pareto_front_counts"]
        desc = " | ".join(
            f"{n}: {info['rounds']}/{counts.get(n, 0)}" for n, info in s["expansion"].items() if n != "Tanpa expand"
        )
        print(f"{s['class_name']:12} | {s['selected_method']:20} | {s['selected_score']:.4f} | {desc}")
    rows = [row for s in summaries for row in s["metrics_comparison"]]
    if rows:
        save_metrics_reports(rt, "specialists", rows)
        print("\nRata-rata F1 TEST per metode (hanya kelas yang memiliki kandidat):")
        for method in dict.fromkeys(row["method"] for row in rows):
            f1 = [row["test_f1"] for row in rows if row["method"] == method and row["status"] == "ok"]
            print(f"  {method:49} {np.mean(f1):.4f} ({len(f1)} kelas)" if f1 else f"  {method:49} tidak ada kandidat")
    return teachers, summaries


# =========================================================================================
# Generalist
# =========================================================================================


@torch.no_grad()
def teacher_targets(rt, images, positions, teachers):
    """Soft target (N,10): each teacher scores every filled crop; max probability across crops."""
    teachers = [teachers[c] for c in range(N_CLASSES)] if isinstance(teachers, dict) else teachers
    target = torch.zeros(len(images), len(teachers))
    for slot in range(positions.shape[1]):
        rows = np.flatnonzero(positions[:, slot, 0] >= 0)
        crops = crop_pad(images, positions, slot)
        for start_row in range(0, len(rows), rt.cfg.bs):
            ids = rows[start_row : start_row + rt.cfg.bs]
            x = prep(torch.from_numpy(crops[ids]).to(rt.device))
            prob = torch.stack([t(x)[:, 0].sigmoid() for t in teachers], dim=1).cpu()
            target[ids] = torch.maximum(target[ids], prob)
    return target


@dataclass
class GeneralistRun:
    """Everything the generalist stages hand to each other."""

    train: tuple
    valid: tuple
    test: tuple
    initial: Generalist
    start: dict
    baseline: list = field(default_factory=list)
    paths: dict = field(default_factory=dict)
    costs: dict = field(default_factory=dict)
    pool: list = field(default_factory=list)
    pair: tuple | None = None
    pair_type: str = ""
    results: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)
    refinements: dict = field(default_factory=dict)
    refine_groups: dict = field(default_factory=dict)
    source: dict | None = None
    metric_history: list = field(default_factory=list)

    @property
    def all_points(self):
        return self.pool + [p for extra, _, _ in self.results.values() for p in extra]


def _record_history(rt, gen, stage, method, points, *, cost=None, source=None, result=None, reason=""):
    if not rt.cfg.record_generalist_history:
        return
    # Rerunning a notebook cell replaces the previous history for that method.
    gen.metric_history[:] = [r for r in gen.metric_history if (r["stage"], r["method"]) != (stage, method)]
    base = dict(stage=stage, method=method, **(cost or {}))
    selected = result["best"] if result is not None else min(points, key=lambda p: p["score"], default=None)
    points = list(points)
    if selected is not None and all(p is not selected for p in points):
        points.append(selected)
    if not points:
        gen.metric_history.append(dict(**base, status=reason or "tidak ada kandidat", selected=False))
    model = deepcopy(gen.initial)
    for index, point in enumerate(points, 1):
        model.load_state_dict(point["state"])
        metrics = classification_metrics(rt, model, gen.valid)
        losses = np.asarray(point["objectives"])
        status = "kembali ke source" if result is not None and selected is source and point is source else "ok"
        row = dict(**base, status=status, checkpoint=index, name=point["name"],
                   step=0 if status == "kembali ke source" else point.get("step"),
                   epoch=point.get("epoch"), selected=point is selected, mean_bce=float(losses.mean()),
                   worst_bce=float(losses.max()), hamming_accuracy=metrics["accuracy"],
                   **{k: metrics[k] for k in ("exact_match_accuracy", "f1_micro", "f1_macro")},
                   **{f"bce_{i}": float(v) for i, v in enumerate(losses)})
        if source is not None:
            diff = losses - source["objectives"]
            row.update(source=source["name"], delta_mean_bce=float(diff.mean()),
                       improved=int((diff < -rt.cfg.refine_atol).sum()), degraded=int((diff > rt.cfg.refine_atol).sum()))
        gen.metric_history.append(row)
        if point is selected or (selected is None and index == len(points)):
            label = status if selected is not None else "percobaan terakhir, tidak lolos seleksi"
            print(f"[Validasi] {method} | {label} | BCE mean/max {row['mean_bce']:.5f}/{row['worst_bce']:.5f} "
                  f"| Hamming/exact {row['hamming_accuracy']:.4f}/{row['exact_match_accuracy']:.4f} "
                  f"| F1 micro/macro {row['f1_micro']:.4f}/{row['f1_macro']:.4f}")
            if source is not None:
                print(f"  Δ mean BCE {row['delta_mean_bce']:+.6f} | head membaik/memburuk "
                      f"{row['improved']}/{row['degraded']} | {base['seconds']:.2f}s "
                      f"| gradient_calls {base['gradient_calls']} | backward_calls {base['backward_calls']}")
    if selected is None:
        print(f"[Validasi] {method} | {reason or 'tidak ada kandidat lolos'}")
    rt.save_rows("generalist_checkpoint_metrics.csv", gen.metric_history)


def explore_generalist(rt, data: FashionSplits, teachers) -> GeneralistRun:
    """Build multi-label canvases (soft targets for train), then baseline + PCGrad/MGDA/FAMO."""
    cfg = rt.cfg
    if len(teachers) != N_CLASSES:
        raise ValueError("Generalist membutuhkan 10 teacher (cfg.classes harus semua kelas).")
    train = generalist_split(
        data.tr_x, data.tr_y, cfg.n_gen_train, 1, lambda canvas, pos: teacher_targets(rt, canvas, pos, teachers)
    )
    valid = generalist_split(data.val_x, data.val_y, cfg.n_gen_valid, 2)
    test = generalist_split(data.te_x, data.te_y, cfg.n_gen_test, 3)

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


def expand_generalist(rt, gen: GeneralistRun) -> None:
    """Expansion with 10-D alpha and objectives; front membership checked in 10-D."""
    gen.results = {"Tanpa expand": ([], 0.0, "Baseline")}
    for name in _expansion_order(rt.cfg):
        print(f"[Generalis] Expansion {name} ...", flush=True)
        gen.results[name], gen.costs["Expansion " + name] = timed_expand(
            rt, gen.pair, name, gen.initial, gen.pool, gen.train, gen.valid, class_id=None
        )
        extra, seconds, reason = gen.results[name]
        _record_history(rt, gen, "Expansion", name, extra, cost=gen.costs["Expansion " + name], reason=reason)
        print(f"  {name}: {len(extra)} kandidat | {seconds:.1f}s | {reason}", flush=True)
    front = _front(gen.all_points)
    for name, (extra, _, _) in gen.results.items():
        if name != "Tanpa expand":
            print(f"[Generalis] {name}: {sum(any(p is q for q in front) for p in extra)}/{len(extra)} di front")
    plot_expansion(rt, gen.pool, gen.pair, gen.results)


def refine_generalist(rt, gen: GeneralistRun) -> None:
    """Expansion controls (matched model steps) + selective refinement from the best checkpoint."""
    cfg = rt.cfg
    if cfg.run_expansion_control:
        base = min(gen.pool, key=lambda p: p["score"])
        for name, _ in gen.results.items():
            if name == "Tanpa expand":
                continue
            budget = gen.costs["Expansion " + name]["model_steps"]
            label = "Kontrol expansion MGDA | " + name
            if budget == 0:
                gen.controls[label] = ([], 0.0, "Tidak ada step model yang bisa dicocokkan")
                _record_history(rt, gen, "Expansion control", label, [], reason=gen.controls[label][2])
                continue
            r = run_refinement(
                rt,
                gen.initial,
                base,
                gen.train,
                gen.valid,
                "joint_mgda",
                label,
                steps=budget,
                lr=cfg.lr,
                weight_decay=0.01,
            )
            gen.controls[label] = (r["history"], r["cost"]["seconds"], "Step model cocok; parent terbaik exploration")
            gen.costs["Expansion " + label] = r["cost"]
            _record_history(rt, gen, "Expansion control", label, r["history"], source=base, cost=r["cost"])

    if not cfg.run_refinement:
        return
    gen.source = min(gen.all_points, key=lambda p: p["score"])
    source_losses = np.asarray(gen.source["objectives"])
    head_ids = np.argsort(-source_losses)[: cfg.refine_heads].tolist()
    print("Source:", gen.source["name"], "| Head target:", [CLASS_NAMES[i] for i in head_ids])
    plan = [
        ("Kontrol joint Mean BCE", "joint_mean", [], 0),
        ("Kontrol joint MGDA", "joint_mgda", [], 0),
        ("Head-only", "head", head_ids, 0),
        ("Backbone-only Mean BCE", "backbone_mean", [], 0),
        ("Backbone-only MGDA", "backbone_mgda", [], 0),
    ]
    plan += [(f"Backbone trade-off k={k}", "tradeoff", [], k) for k in cfg.refine_k]
    for name, mode, heads, k in plan:
        gen.refinements[name] = run_refinement(rt, gen.initial, gen.source, gen.train, gen.valid, mode, name, heads, k)
        r = gen.refinements[name]
        _record_history(rt, gen, "Refinement", name, r["history"], source=gen.source, cost=r["cost"], result=r)

    if cfg.run_alternating:
        current, costs, stage_history, phase_results = gen.source, [], [], []
        b = cfg.refine_steps // 3
        for mode, steps, k in [("head", b, 0), ("backbone_mgda", b, 0), ("tradeoff", cfg.refine_steps - 2 * b, 2)]:
            heads = np.argsort(-current["objectives"])[: cfg.refine_heads].tolist() if mode == "head" else []
            r = run_refinement(
                rt, gen.initial, current, gen.train, gen.valid, mode, "Alternating " + mode, heads, k, steps
            )
            costs.append(r["cost"])
            stage_history.extend(r["history"])
            phase_results.append(r)
            if r["best"] is not None:
                current = r["best"]
        accepted, best = select_refinement(
            cfg, gen.source, [current] if current is not gen.source else [], "tradeoff", k=2
        )
        gen.refinements["Alternating head/backbone"] = dict(
            name="Alternating head/backbone",
            mode="alternating",
            heads=[],
            k=2,
            history=stage_history,
            accepted=accepted,
            best=best,
            cost=sum_cost(costs),
            phases=phase_results,
        )
        r = gen.refinements["Alternating head/backbone"]
        _record_history(rt, gen, "Refinement", r["name"], stage_history, source=gen.source, cost=r["cost"], result=r)

    if cfg.run_gradient_agreement:
        for limit in cfg.gradient_dissent_limits:
            r = refine_agreement(rt, gen, limit)
            gen.refinements[r["name"]] = r
            _record_history(rt, gen, "Refinement", r["name"], r["history"], source=gen.source, cost=r["cost"], result=r)

    gen.refine_groups = {
        name: (r["accepted"], r["cost"], f"{len(r['accepted'])}/{len(r['history'])} kandidat lolos")
        for name, r in gen.refinements.items()
    }

    # Per-head before/after on valid and test; every attempt (accepted or not) on valid.
    refine_rows, head_rows, diagnostic_rows, attempt_rows = [], [], [], []
    atol = cfg.refine_atol
    source_test, _ = evaluate(rt, model_from_point(gen.initial, gen.source), gen.test, return_components=True)
    diagnostic_rows.append(dict(method="Source", **backbone_diagnostics(rt, gen.initial, gen.source, gen.valid)))
    for name, r in gen.refinements.items():
        p = r["best"]
        row = dict(
            method=name,
            status="kembali ke source" if p is gen.source else ("ok" if p is not None else "tidak ada kandidat lolos"),
            heads=r["heads"],
            k=r["k"],
            candidates=len(r["history"]),
            accepted=len(r["accepted"]),
            **r["cost"],
        )
        for attempt in r["history"]:
            stat = loss_changes(source_losses, attempt["objectives"], atol)
            attempt_rows.append(
                dict(
                    method=name,
                    phase=attempt["name"],
                    step=attempt.get("step"),
                    accepted=any(attempt is q for q in r["accepted"]),
                    objectives=attempt["objectives"].tolist(),
                    **{key: val for key, val in stat.items() if key != "relative"},
                )
            )
        if p is not None:
            test_loss, _ = evaluate(rt, model_from_point(gen.initial, p), gen.test, return_components=True)
            for split, old, new in [("valid", source_losses, p["objectives"]), ("test", source_test, test_loss)]:
                stat = loss_changes(old, new, atol)
                row.update({split + "_" + key: val for key, val in stat.items() if key != "relative"})
                for i, cls in enumerate(CLASS_NAMES):
                    head_rows.append(
                        dict(
                            method=name,
                            split=split,
                            head=i,
                            class_name=cls,
                            before=float(old[i]),
                            after=float(new[i]),
                            reduction_pct=float(stat["relative"][i] * 100),
                        )
                    )
            row["changed_parameters"] = [k for k, v in gen.source["state"].items() if not torch.equal(v, p["state"][k])]
            diagnostic_rows.append(dict(method=name, **backbone_diagnostics(rt, gen.initial, p, gen.valid)))
        refine_rows.append(row)
        print(
            name,
            "|",
            row["status"],
            "| mean valid:",
            row.get("valid_mean_after"),
            "| head membaik:",
            row.get("valid_improved"),
        )
    rt.save_rows("generalist_refinement.csv", refine_rows)
    rt.save_rows("generalist_refinement_attempts.csv", attempt_rows)
    rt.save_rows("generalist_refinement_per_head.csv", head_rows)
    rt.save_rows("generalist_backbone_diagnostics.csv", diagnostic_rows)
    if head_rows:
        plot_refinement_heads(rt, source_losses, gen.refinements)


def evaluate_generalist(rt, gen: GeneralistRun):
    """HV/IGD+ report, per-method multi-label metrics, winner selection (validation only)."""
    cfg = rt.cfg
    pareto_rows, pareto_eval = report_pareto(
        rt, "generalist", gen.baseline, gen.paths, gen.pool, gen.results | gen.controls, gen.costs, gen.refine_groups
    )
    plot_pareto_quality(rt, pareto_rows, pareto_eval, gen.paths)

    candidates = list(gen.all_points)
    groups = [
        ("Tanpa exploration/expansion", gen.baseline, "Baseline"),
        ("Exploration terbaik", gen.pool, "Exploration"),
    ]
    groups += [(f"Exploration {m}", gen.paths[m], "Exploration") for m in EXPLORATION_METHODS]
    groups += [
        (f"Expansion {n}", extra, "Expansion") for n, (extra, _, _) in gen.results.items() if n != "Tanpa expand"
    ]
    groups += [(n, extra, "Expansion control") for n, (extra, _, _) in gen.controls.items()]
    # Each refinement was already selected by its own constraint; do not re-select by minimax.
    groups += [(n, [r["best"]] if r["best"] is not None else [], "Refinement") for n, r in gen.refinements.items()]
    candidates += [r["best"] for r in gen.refinements.values() if r["best"] is not None]
    comparison = evaluate_method_groups(
        rt,
        gen.initial,
        groups,
        gen.valid,
        gen.test,
        class_id=None,
        unavailable_reasons={f"Expansion {n}": reason for n, (_, _, reason) in gen.results.items()}
        | {n: "Tidak ada kandidat memenuhi kriteria validasi" for n in gen.refinements}
        | {"Tanpa exploration/expansion": "Baseline tidak dijalankan (run_baseline=False)"},
    )
    print_comparison(comparison, title="GENERALIST — MULTILABEL 10 KELAS")
    save_metrics_reports(rt, "generalist", comparison)
    per_class_rows = [
        dict(method=row["method"], stage=row["stage"], status=row["status"], split=split, **detail)
        for row in comparison
        for split in ("valid", "test")
        for detail in row.get(f"{split}_per_class", [])
    ]
    rt.save_rows("generalist_metrics_per_class.csv", per_class_rows)

    winner = min(candidates, key=lambda p: p["score"])
    best_model = deepcopy(gen.initial)
    best_model.load_state_dict(winner["state"])
    best_model.eval()
    test_objectives, test_xy = evaluate(rt, best_model, gen.test, return_components=True)
    print("\nGENERALIS TERPILIH:", winner["name"])
    print("Validasi 10 objektif:", np.round(winner["objectives"], 4))
    print("Validasi minimax 10 kelas:", round(winner["score"], 5))
    print("Test 10 objektif:", np.round(test_objectives, 4))
    print("Test proyeksi hadir/tidak:", np.round(test_xy, 4))
    if rt.wandb_run is not None:
        test_metrics = classification_metrics(rt, best_model, gen.test)
        rt.log(
            {
                "generalist/selected_valid_minimax": winner["score"],
                "generalist/test_minimax": float(np.max(test_objectives)),
                **{f"generalist/test_{k}": v for k, v in test_metrics.items() if isinstance(v, (int, float))},
            }
        )
    if cfg.save_teachers:
        torch.save(
            {
                "architecture": f"Generalist-{cfg.backbone_gen}-10heads",
                "selected_method": winner["name"],
                "valid_objectives": winner["objectives"].tolist(),
                "valid_projection_xy": winner["xy"].tolist(),
                "score": winner["score"],
                "alpha": None if winner["alpha"] is None else winner["alpha"].tolist(),
                "alpha_effective": None
                if alpha_for_comparison(winner) is None
                else alpha_for_comparison(winner).tolist(),
                "state_dict": winner["state"],
            },
            rt.path("checkpoints", "generalist_best.pt"),
        )
    plot_generalist_winner(rt, winner, comparison)
    return winner, comparison


# =========================================================================================


def run_pipeline(cfg: Config):
    """Run every stage the config enables. Returns a dict with the stage outputs."""
    rt = start_run(cfg)
    try:
        data = load_data(rt)
        teachers, summaries = train_specialists(rt, data)
        out = dict(rt=rt, teachers=teachers, summaries=summaries)
        if rt.cfg.run_generalist:
            gen = explore_generalist(rt, data, teachers)
            expand_generalist(rt, gen)
            refine_generalist(rt, gen)
            out["generalist"] = gen
            out["winner"], out["comparison"] = evaluate_generalist(rt, gen)
        print(f"\nSelesai. Hasil: {rt.run_dir}")
        return out
    finally:
        rt.finish()
