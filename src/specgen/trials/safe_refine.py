"""Safe top-down refinement of the generalist (experiments/try/01).

Goal: lower the loss of the weakest heads without hurting the other heads (keep the multi-task
model good), at a cost close to one refinement method of the reference pipeline.

Stage 1 - every head, per-head selection
    With the backbone frozen, head i's validation BCE depends only on (backbone, head i), so the
    10 heads are separable. All heads are trained at once and, for EACH head, the checkpoint with
    its lowest validation loss is kept. The composed model reaches all per-head minima together,
    so no head is worse than the source (a Pareto improvement).

    Same rng seed (cfg.seed + 101), optimiser (AdamW, refine_lr, no weight decay), steps, interval
    and loss scale (1/refine_heads) as the pipeline's "Head-only" => each of Head-only's target heads
    follows exactly the same trajectory here (AdamW is per-parameter). The per-head minimum over
    the same checkpoints is therefore <= Head-only's best on EVERY head.

Stage 2.. - one backbone layer group at a time, from the top (closest to the heads) down
    Only that layer is trainable. The weakest heads W are pushed along
        d = argmin ||d - g||^2   s.t.   G_P d >= 0
    g   = gradient of mean BCE over W  (+ `anchor` x BCE between the protected heads' logits and
          the logits of the point the stage started from; zero gradient at the start, it only
          resists drift further away),
    G_P = gradients of the protected heads' BCE.
    The dual is a |P| x |P| non-negative least squares problem (|P| <= 9), so it is cheap. KKT
    gives g.d = ||d||^2 >= 0 (d still lowers the target) and G_P d >= 0 (to first order no
    protected loss rises). The update theta -= lr * d / rms(d) keeps that exact direction (Adam
    would rescale each coordinate and break the guarantee) with an Adam-like step size.
    Afterwards every head is re-fitted with the stage-1 rule, then a validation gate accepts the
    stage only if the mean loss drops, the max loss does not rise, and no head exceeds
    (1 + max_degradation) x its source value. A rejected stage is rolled back and, by default,
    the descent stops (going deeper only when it is needed and safe).

Guarantees, on VALIDATION (the split used for every selection in this repo):
    G1  final mean < source mean (when a stage is accepted), final max <= source max, and every
        head <= (1 + max_degradation) x source.
    G2  stage-1 point <= Head-only's best on every head; final mean and max <= stage 1, hence
        <= Head-only's mean and max.
Test numbers carry no guarantee; they are reported next to the other methods.
"""

from __future__ import annotations

import dataclasses
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import nnls

from ..data import CLASS_NAMES, N_CLASSES, prep
from ..losses import evaluate, head_losses
from ..mtl import flat_grads
from ..pareto.explore import checkpoint
from ..pareto.refine import model_from_point

__all__ = [
    "SafeRefineConfig",
    "safe_direction",
    "backbone_layers",
    "head_stage",
    "layer_stage",
    "safe_topdown_refine",
    "crosscheck",
    "compare_with_reference_run",
    "plot_safe_refinement",
]


@dataclass(frozen=True)
class SafeRefineConfig:
    name: str = "Safe top-down"
    weak_heads: int | None = None
    """Heads treated as weak in the backbone stages. None = cfg.refine_heads."""
    head_steps: int | None = None
    """Stage-1 steps. None = cfg.refine_steps (G2 versus Head-only needs this)."""
    backbone_steps: int | None = None
    """Steps for all backbone layers together, split evenly. None = cfg.refine_steps."""
    max_layers: int = 2
    """How many backbone layer groups to try, top-down (cnn has 2; ResNet: layer4, layer3, ...)."""
    refit_steps: int | None = None
    """Head re-fit after each backbone layer. None = cfg.refine_every."""
    head_lr: float | None = None
    """AdamW lr for head stages. None = cfg.refine_lr (G2 needs this)."""
    backbone_lr: float | None = None
    """RMS size of one normalised backbone step. None = cfg.refine_lr."""
    anchor: float = 1.0
    """Weight of the output anchor for the protected heads (0 disables)."""
    max_degradation: float = 0.01
    """Largest relative rise of any head versus the SOURCE that the gate allows."""
    stop_on_reject: bool = True

    def override(self, **changes) -> SafeRefineConfig:
        """Return a copy with some fields changed. Unknown names raise TypeError."""
        return dataclasses.replace(self, **changes)

    def resolved(self, cfg) -> SafeRefineConfig:
        """Fill the None fields from the pipeline Config (smoke runs shrink automatically)."""
        return dataclasses.replace(
            self,
            weak_heads=cfg.refine_heads if self.weak_heads is None else self.weak_heads,
            head_steps=cfg.refine_steps if self.head_steps is None else self.head_steps,
            backbone_steps=cfg.refine_steps if self.backbone_steps is None else self.backbone_steps,
            refit_steps=cfg.refine_every if self.refit_steps is None else self.refit_steps,
            head_lr=cfg.refine_lr if self.head_lr is None else self.head_lr,
            backbone_lr=cfg.refine_lr if self.backbone_lr is None else self.backbone_lr,
        )


# =========================================================================================
# Math
# =========================================================================================


def safe_direction(g: torch.Tensor, G: torch.Tensor | None):
    """d = argmin ||d - g||^2 subject to G d >= 0. Returns (d, lam) with d = g + lam @ G.

    Dual: min_{lam >= 0} 1/2 lam^T M lam + b^T lam, M = G G^T, b = G g. With M = L L^T this is the
    non-negative least squares problem min ||L^T lam - c||, c = -L^{-1} b (size |P| x |P|).
    """
    if G is None or len(G) == 0:
        return g, g.new_zeros(0)
    # Only the small |P| x |P| system is moved to float64 (G itself can be large for ResNet layers).
    b = (G @ g).double()
    if bool((b >= 0).all()):
        return g, g.new_zeros(len(G))  # no conflict: plain gradient
    M = (G @ G.T).double()
    eye = torch.eye(len(G), dtype=M.dtype, device=M.device)
    ridge = 1e-12 * float(M.diagonal().mean()) + 1e-30
    try:
        L = torch.linalg.cholesky(M + ridge * eye)
        c = -torch.linalg.solve_triangular(L, b[:, None], upper=False)[:, 0]
        sol, _ = nnls(L.T.cpu().numpy(), c.cpu().numpy(), maxiter=50 * len(G))
        lam = torch.as_tensor(sol, dtype=M.dtype, device=M.device)
    except (RuntimeError, torch.linalg.LinAlgError):
        # Fallback: projected gradient on the dual.
        lam = torch.zeros(len(G), dtype=M.dtype, device=M.device)
        step = 1.0 / float(torch.linalg.eigvalsh(M).max().clamp_min(1e-30))
        for _ in range(2000):
            lam = (lam - step * (M @ lam + b)).clamp_min(0)
    lam = lam.to(G.dtype)
    return g + lam @ G, lam


def gate(new, source, current, max_degradation, atol):
    """Validation acceptance rule for a backbone stage. Returns (accepted, checks).

    The max check has no tolerance so that max never drifts upward across stages (needed for G2).
    """
    n, s, c = (np.asarray(v, dtype=np.float64) for v in (new, source, current))
    checks = dict(
        within_source=bool(np.all(n <= s * (1 + max_degradation) + atol)),
        max_not_worse=bool(n.max() <= c.max()),
        mean_better=bool(n.mean() < c.mean() - atol),
    )
    return all(checks.values()), checks


def pareto_gate(new, current, atol):
    """Acceptance rule for a head-only stage: no head worse, at least one head better."""
    n, c = np.asarray(new, dtype=np.float64), np.asarray(current, dtype=np.float64)
    checks = dict(
        no_head_worse=bool(np.all(n <= c + atol)),
        some_head_better=bool(np.any(n < c - atol)),
        max_not_worse=bool(n.max() <= c.max()),
    )
    return all(checks.values()), checks


# =========================================================================================
# Stages
# =========================================================================================


def backbone_layers(model, max_layers):
    """Top-down list of (qualified name, module) for backbone children that hold parameters."""
    layers = [(f"backbone.{n}", m) for n, m in model.backbone.named_children() if any(True for _ in m.parameters())]
    return layers[::-1][:max_layers]


def _head_snapshot(model, i):
    return {k: v.detach().clone() for k, v in model.heads[i].state_dict().items()}


def head_stage(rt, model, start, train, valid, steps, lr, every, loss_scale, seed, name):
    """Train every head (backbone frozen); keep each head's best validation checkpoint.

    `start` is the checkpoint of the state to begin from (its objectives are the per-head values
    to beat). Returns (composed checkpoint, list of raw checkpoints).
    Mirrors pipeline 'Head-only' (refine.run_refinement, mode='head') step for step.
    """
    cfg = rt.cfg
    model.load_state_dict(start["state"])
    model.requires_grad_(False)
    model.heads.requires_grad_(True)
    optimizer = torch.optim.AdamW(list(model.heads.parameters()), lr=lr, weight_decay=0.0)
    rng = torch.Generator().manual_seed(seed)
    n = len(model.heads)
    best = np.asarray(start["objectives"], dtype=np.float64).copy()
    best_state = [_head_snapshot(model, i) for i in range(n)]
    best_step = [0] * n
    history = []
    for step in range(1, steps + 1):
        ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
        model.train()
        model.backbone.eval()
        optimizer.zero_grad(set_to_none=True)
        losses = head_losses(rt, model, (train[0][ids], train[1][ids]))
        rt.work["backward_calls"] += 1
        (losses.sum() / loss_scale).backward()  # head i gets grad(L_i)/loss_scale, like Head-only
        rt.work["optimizer_steps"] += 1
        rt.work["model_steps"] += 1
        optimizer.step()
        if step % every == 0 or step == steps:
            cp = checkpoint(rt, model, name, valid)
            cp["step"], cp["phase"] = step, "heads"
            history.append(cp)
            for i, value in enumerate(cp["objectives"]):
                if value < best[i]:
                    best[i], best_state[i], best_step[i] = value, _head_snapshot(model, i), step
    for i, state in enumerate(best_state):
        model.heads[i].load_state_dict(state)
    composed = checkpoint(rt, model, name, valid)
    composed["phase"] = "heads (per-head best)"
    composed["chosen_steps"] = best_step
    composed["composition_error"] = float(np.max(np.abs(composed["objectives"] - best)))
    return composed, history


def _scores_and_losses(rt, model, images, labels):
    """Generalist math of losses.loss_components, also returning the input and logits."""
    rt.work["loss_calls"] += 1
    rt.work["objective_values"] += N_CLASSES
    x = prep(images.to(rt.device))
    scores = model(x)
    present = labels.to(device=rt.device, dtype=scores.dtype)
    targets = torch.stack([present, 1.0 - present], dim=2)
    bce = F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
    return x, scores, bce.mean(dim=(0, 2))


def layer_stage(rt, model, layer, anchor_model, weak, protected, train, valid, steps, lr, anchor, every, seed, name):
    """Train ONE backbone layer along the safe direction. Returns (checkpoints, stats)."""
    cfg = rt.cfg
    model.requires_grad_(False)
    layer.requires_grad_(True)
    model.eval()  # BatchNorm running statistics stay fixed; gradients still flow
    params = [p for p in layer.parameters() if p.requires_grad]
    rng = torch.Generator().manual_seed(seed)
    history, active, skipped, cosines = [], [], 0, []
    for step in range(1, steps + 1):
        ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
        x, scores, losses = _scores_and_losses(rt, model, train[0][ids], train[1][ids])
        target = losses[weak].mean()
        if anchor > 0 and protected:
            with torch.no_grad():
                reference = anchor_model(x)[:, protected].sigmoid()
            target = target + anchor * F.binary_cross_entropy_with_logits(scores[:, protected], reference)
        g = flat_grads(rt, target.unsqueeze(0), params)[0]
        G = flat_grads(rt, losses[protected], params) if protected else None
        d, lam = safe_direction(g, G)
        active.append(int((lam > 0).sum()))
        rms = d.norm() / math.sqrt(d.numel())
        if not torch.isfinite(rms) or float(rms) <= 1e-12:
            skipped += 1  # no safe descent direction on this batch
        else:
            cosines.append(float(g @ d / (g.norm() * d.norm()).clamp_min(1e-30)))
            update = d * (lr / rms)
            offset = 0
            with torch.no_grad():
                for p in params:
                    size = p.numel()
                    p.sub_(update[offset : offset + size].view_as(p))
                    offset += size
            rt.work["optimizer_steps"] += 1
            rt.work["model_steps"] += 1
        if step % every == 0 or step == steps:
            cp = checkpoint(rt, model, name, valid)
            cp["step"], cp["phase"] = step, "layer"
            history.append(cp)
    stats = dict(
        mean_active_constraints=float(np.mean(active)) if active else 0.0,
        skipped_steps=skipped,
        mean_cosine_g_d=float(np.mean(cosines)) if cosines else None,
    )
    return history, stats


# =========================================================================================
# Driver
# =========================================================================================


def _names(ids):
    return [CLASS_NAMES[i] for i in ids]


def safe_topdown_refine(rt, gen, scfg: SafeRefineConfig | None = None):
    """Run the method from the same source as refine_generalist and register it in `gen`.

    Adds gen.refinements[name] and gen.refine_groups[name], so evaluate_generalist() includes it
    in the HV report, the metric comparison and the winner selection. Writes
    reports/try_safe_refinement_stages.csv.
    """
    cfg = rt.cfg
    s = (scfg or SafeRefineConfig()).resolved(cfg)
    source = gen.source if gen.source is not None else min(gen.all_points, key=lambda p: p["score"])
    src = np.asarray(source["objectives"], dtype=np.float64)
    atol = cfg.refine_atol
    model = model_from_point(gen.initial, source)
    first_weak = [int(i) for i in np.argsort(-src)[: s.weak_heads]]
    print("Source:", source["name"], "| head terlemah:", _names(first_weak))
    stages, history, accepted = [], [], []
    state = dict(current=source, stage1=None)

    def stage_row(stage, phase, layer, weak, before, after, ok, checks, **extra):
        b, a = np.asarray(before["objectives"]), np.asarray(after["objectives"])
        row = dict(
            stage=stage,
            phase=phase,
            layer=layer,
            weak_heads=_names(weak),
            accepted=ok,
            **checks,
            mean_before=float(b.mean()),
            mean_after=float(a.mean()),
            max_before=float(b.max()),
            max_after=float(a.max()),
            weak_mean_before=float(b[weak].mean()) if weak else None,
            weak_mean_after=float(a[weak].mean()) if weak else None,
            heads_improved=int((b - a > atol).sum()),
            heads_degraded=int((a - b > atol).sum()),
            **extra,
        )
        print(
            f"  [{stage}] {phase:28s} {layer:14s} | mean {row['mean_before']:.5f} -> {row['mean_after']:.5f}"
            f" | max {row['max_before']:.5f} -> {row['max_after']:.5f} | {'DITERIMA' if ok else 'ditolak'}"
        )
        return row

    def loop():
        # ---- Stage 1: all heads, per-head selection --------------------------------------
        point, hist = head_stage(
            rt,
            model,
            source,
            gen.train,
            gen.valid,
            s.head_steps,
            s.head_lr,
            cfg.refine_every,
            s.weak_heads,
            cfg.seed + 101,
            s.name + " | heads",
        )
        history.extend(hist)
        state["stage1"] = point
        ok, checks = pareto_gate(point["objectives"], src, atol)
        stages.append(
            stage_row(
                1,
                "semua head (per-head best)",
                "heads",
                first_weak,
                source,
                point,
                ok,
                checks,
                steps=s.head_steps,
                chosen_steps=point["chosen_steps"],
                composition_error=point["composition_error"],
            )
        )
        if ok:
            accepted.append(point)
            state["current"] = point

        # ---- Stage 2..: backbone layers, top-down ----------------------------------------
        layers = backbone_layers(model, s.max_layers)
        per_layer = s.backbone_steps // max(len(layers), 1)
        if per_layer <= 0:
            return
        modules = dict(model.named_modules())
        for li, (lname, _) in enumerate(layers):
            current = state["current"]
            cur = np.asarray(current["objectives"], dtype=np.float64)
            order = np.argsort(-cur)
            weak = order[: s.weak_heads].tolist()
            protected = sorted(order[s.weak_heads :].tolist())
            model.load_state_dict(current["state"])
            anchor_model = deepcopy(model).eval().requires_grad_(False)
            every = max(1, min(cfg.refine_every, per_layer))
            hist, stats = layer_stage(
                rt,
                model,
                modules[lname],
                anchor_model,
                weak,
                protected,
                gen.train,
                gen.valid,
                per_layer,
                s.backbone_lr,
                s.anchor,
                every,
                cfg.seed + 301 + li,
                f"{s.name} | {lname}",
            )
            del anchor_model
            history.extend(hist)
            candidate = min(hist, key=lambda p: (p["score"], float(np.mean(p["objectives"]))))
            refit, rhist = head_stage(
                rt,
                model,
                candidate,
                gen.train,
                gen.valid,
                s.refit_steps,
                s.head_lr,
                max(1, s.refit_steps // 2),
                s.weak_heads,
                cfg.seed + 401 + li,
                f"{s.name} | {lname} + re-fit head",
            )
            history.extend(rhist)
            ok, checks = gate(refit["objectives"], src, cur, s.max_degradation, atol)
            stages.append(
                stage_row(
                    li + 2,
                    "layer + re-fit head",
                    lname,
                    weak,
                    current,
                    refit,
                    ok,
                    checks,
                    steps=per_layer + s.refit_steps,
                    layer_candidate_step=candidate["step"],
                    layer_candidate_mean=float(np.mean(candidate["objectives"])),
                    layer_candidate_max=candidate["score"],
                    **stats,
                )
            )
            if ok:
                accepted.append(refit)
                state["current"] = refit
            elif s.stop_on_reject:
                print("  Tahap ditolak: kembali ke titik sebelumnya dan berhenti turun ke layer lebih dalam.")
                break
        model.load_state_dict(state["current"]["state"])

    _, cost = rt.timed(loop)
    final = state["current"]
    best = final if final is not source else None
    result = dict(
        name=s.name,
        mode="safe_topdown",
        heads=first_weak,
        k=0,
        history=history,
        accepted=accepted,
        best=best,
        cost=cost,
        stages=stages,
        stage1=state["stage1"],
        config=dataclasses.asdict(s),
    )
    gen.refinements[s.name] = result
    gen.refine_groups[s.name] = (accepted, cost, f"{len(accepted)}/{len(stages)} tahap diterima")
    rt.save_rows("try_safe_refinement_stages.csv", stages)
    rt.save_json("try_safe_refinement_config.json", result["config"])
    print(
        f"{s.name}: {len(accepted)}/{len(stages)} tahap diterima | {cost['seconds']:.2f}s | "
        f"mean valid {src.mean():.5f} -> {np.mean(final['objectives']):.5f} | "
        f"max valid {src.max():.5f} -> {final['score']:.5f}"
    )
    return result


# =========================================================================================
# Cross-checks
# =========================================================================================


def crosscheck(rt, gen, name="Safe top-down", reference="Head-only"):
    """Compare every refinement method from the same source (valid + test) and check G1/G2.

    Writes reports/try_refinement_comparison.csv and reports/try_guarantees.json.
    Returns (rows, checks).
    """
    cfg = rt.cfg
    atol = cfg.refine_atol
    source = gen.source if gen.source is not None else min(gen.all_points, key=lambda p: p["score"])
    src = np.asarray(source["objectives"], dtype=np.float64)
    src_test, _ = evaluate(rt, model_from_point(gen.initial, source), gen.test, return_components=True)
    rows = [
        dict(
            method="Source",
            status="ok",
            valid_mean=float(src.mean()),
            valid_max=float(src.max()),
            test_mean=float(src_test.mean()),
            test_max=float(src_test.max()),
            seconds=0.0,
        )
    ]
    for method, r in gen.refinements.items():
        cost = r["cost"]
        base = dict(
            method=method,
            seconds=cost.get("seconds"),
            model_steps=cost.get("model_steps"),
            gradient_calls=cost.get("gradient_calls"),
            backward_calls=cost.get("backward_calls"),
        )
        p = r["best"]
        if p is None:
            rows.append(dict(status="tidak ada kandidat lolos", **base))
            continue
        v = np.asarray(p["objectives"], dtype=np.float64)
        t, _ = evaluate(rt, model_from_point(gen.initial, p), gen.test, return_components=True)
        rows.append(
            dict(
                status="ok",
                valid_mean=float(v.mean()),
                valid_max=float(v.max()),
                valid_heads_improved=int((src - v > atol).sum()),
                valid_heads_degraded=int((v - src > atol).sum()),
                valid_max_degradation_pct=float(100 * np.maximum((v - src) / np.maximum(src, 1e-12), 0).max()),
                test_mean=float(t.mean()),
                test_max=float(t.max()),
                test_heads_improved=int((src_test - t > atol).sum()),
                test_heads_degraded=int((t - src_test > atol).sum()),
                **base,
            )
        )
    rt.save_rows("try_refinement_comparison.csv", rows)

    print(f"\n{'Metode':40} {'mean val':>9} {'max val':>9} {'mean test':>10} {'max test':>9} {'+/- val':>8} {'detik':>8}")
    for row in rows:
        if row["status"] != "ok":
            print(f"{row['method'][:40]:40} {row['status']}")
            continue
        pm = f"{row.get('valid_heads_improved', '-')}/{row.get('valid_heads_degraded', '-')}"
        print(
            f"{row['method'][:40]:40} {row['valid_mean']:9.5f} {row['valid_max']:9.5f} {row['test_mean']:10.5f}"
            f" {row['test_max']:9.5f} {pm:>8} {row['seconds'] or 0:8.2f}"
        )
    print("(+/- val = jumlah head membaik/memburuk dibanding source pada validasi)")

    checks = {}
    mine = gen.refinements.get(name)
    if mine is not None and mine["best"] is not None:
        v = np.asarray(mine["best"]["objectives"], dtype=np.float64)
        eps = mine["config"]["max_degradation"]
        checks["G1: mean valid < source"] = bool(v.mean() < src.mean())
        checks["G1: max valid <= source"] = bool(v.max() <= src.max() + atol)
        checks["G1: tiap head <= (1+eps) x source"] = bool(np.all(v <= src * (1 + eps) + atol))
        ref = gen.refinements.get(reference)
        stage1 = mine.get("stage1")
        c = mine["config"]
        g2_applies = (c["head_steps"], c["head_lr"], c["weak_heads"]) == (
            cfg.refine_steps,
            cfg.refine_lr,
            cfg.refine_heads,
        )
        if not g2_applies:
            checks["G2 tidak berlaku: head_steps/head_lr/weak_heads berbeda dari Head-only"] = True
        elif ref is not None and ref["best"] is not None and stage1 is not None:
            h = np.asarray(ref["best"]["objectives"], dtype=np.float64)
            s1 = np.asarray(stage1["objectives"], dtype=np.float64)
            checks[f"G2: tahap 1 <= {reference} di semua head"] = bool(np.all(s1 <= h + 1e-6))
            checks[f"G2: mean akhir <= {reference}"] = bool(v.mean() <= h.mean() + 1e-6)
            checks[f"G2: max akhir <= {reference}"] = bool(v.max() <= h.max() + 1e-6)
        elif ref is not None:
            checks[f"G2: {reference} tidak punya kandidat lolos (tidak ada yang dibandingkan)"] = True
        times = [r["cost"]["seconds"] for n, r in gen.refinements.items() if n != name]
        if times:
            checks["waktu / median metode lain"] = round(mine["cost"]["seconds"] / float(np.median(times)), 3)
    elif mine is not None:
        checks["Tidak ada tahap diterima (hasil = source)"] = True
    print("\nCek jaminan (validasi):")
    for key, value in checks.items():
        print(f"  {key}: {value}")
    rt.save_json("try_guarantees.json", checks)
    return rows, checks


def compare_with_reference_run(rt, reference_run="01_fashion_cnn_full-pipeline", run_dir=None):
    """Compare this run's shared refinement numbers with the latest experiments/01 run.

    Both runs must use the same config (apart from bookkeeping fields). If they do, the shared
    stages (specialists -> exploration -> expansion -> refinement) must give the same numbers,
    which shows the new method was added without changing anything upstream.
    Returns a list of rows (empty when no reference run is found).
    """
    import csv

    cfg = rt.cfg
    name = reference_run + ("-smoke" if cfg.smoke and not reference_run.endswith("-smoke") else "")
    if run_dir is None:
        folder = Path(cfg.results_root) / name
        runs = sorted(p for p in folder.glob("*") if (p / "reports" / "generalist_refinement.csv").exists())
        if not runs:
            print(f"Tidak ada run referensi di {folder}. Jalankan experiments/01 dengan config yang sama dulu.")
            return []
        run_dir = runs[-1]
    run_dir = Path(run_dir)
    ignore = {"run_name", "results_root", "data_root", "wandb", "wandb_project", "show_plots", "device"}
    ref_cfg = json.loads((run_dir / "config.json").read_text())["config"]
    ours = json.loads((rt.run_dir / "config.json").read_text())["config"]
    diff = {k: (ref_cfg.get(k), ours.get(k)) for k in set(ref_cfg) | set(ours) if k not in ignore}
    diff = {k: v for k, v in diff.items() if v[0] != v[1]}
    if diff:
        print("Config berbeda dari run referensi, perbandingan tidak apple-to-apple:", diff)

    def read(path):
        with path.open(encoding="utf-8-sig") as f:
            return {row["method"]: row for row in csv.DictReader(f)}

    ours_csv = rt.run_dir / "reports" / "generalist_refinement.csv"
    if not ours_csv.exists():
        print("Run ini belum punya generalist_refinement.csv (run_refinement=False?); tidak ada yang dibandingkan.")
        return []
    theirs = read(run_dir / "reports" / "generalist_refinement.csv")
    mine = read(ours_csv)
    rows = []
    for method in theirs.keys() & mine.keys():
        for key in ("valid_mean_after", "valid_max_after", "test_mean_after"):
            a, b = theirs[method].get(key), mine[method].get(key)
            if a in (None, "") or b in (None, ""):
                continue
            rows.append(dict(method=method, metric=key, reference=float(a), this_run=float(b), abs_diff=abs(float(a) - float(b))))
    worst = max((r["abs_diff"] for r in rows), default=None)
    print(f"Run referensi: {run_dir}")
    print(f"{len(rows)} angka refinement dibandingkan | selisih absolut maksimum: {worst}")
    rt.save_rows("try_crosscheck_vs_01.csv", rows)
    return rows


def plot_safe_refinement(
    rt, gen, name="Safe top-down", others=("Head-only", "Backbone-only MGDA", "Alternating head/backbone")
):
    """Per-head validation BCE (left) and quality vs time for every refinement method (right)."""
    import matplotlib.pyplot as plt

    source = gen.source if gen.source is not None else min(gen.all_points, key=lambda p: p["score"])
    fig, axes = plt.subplots(1, 2, figsize=(17, 5))
    axes[0].plot(CLASS_NAMES, source["objectives"], "k--o", label="Source")
    for method in (*others, name):
        r = gen.refinements.get(method)
        if r is not None and r["best"] is not None:
            style = "o-" if method == name else ".-"
            axes[0].plot(CLASS_NAMES, r["best"]["objectives"], style, lw=2.5 if method == name else 1, label=method)
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(ylabel="BCE validasi per head", title="Per head: source vs refinement")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    for method, r in gen.refinements.items():
        if r["best"] is None:
            continue
        x, y = r["cost"]["seconds"], float(np.mean(r["best"]["objectives"]))
        axes[1].scatter(x, y, s=80 if method == name else 30, marker="*" if method == name else "o")
        axes[1].annotate(method, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axes[1].axhline(float(np.mean(source["objectives"])), color="k", ls="--", lw=1, label="Source")
    axes[1].set(xlabel="Waktu (detik)", ylabel="Mean BCE validasi", title="Kualitas vs waktu")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    rt.save_figure(fig, "try_safe_refinement")
