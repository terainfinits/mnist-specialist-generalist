"""Pareto expansion: MINRES (Hessian-vector products, matrix-free) and midpoint-alpha variants.

- Midpoint lama: (alpha_raw_FAMO + alpha_MGDA)/2, kept as an ablation.
- Midpoint efektif: (alpha_eff_FAMO + alpha_MGDA)/2, then MGDA re-exploration from there.
- MINRES needs only ONE (MGDA) checkpoint: it solves (H + damp*I) v = -(g_i - g_j) with
  scipy MINRES using HVPs, takes a bounded step, then corrects with MGDA.

Every candidate is trained on train, selected on validation minimax BCE; it explores an
empirical candidate front, not a guaranteed global Pareto front.
"""

from __future__ import annotations

import inspect
import time
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, minres

from ..data import N_CLASSES
from ..losses import head_losses
from ..mtl import FAMO, flat_grads, mgda_weights, train_step
from .explore import alpha_for_comparison, checkpoint, dominates, normalize_alpha

# ---------------------------------------------------------------------------------------
# Pair selection
# ---------------------------------------------------------------------------------------


def _extremes(points, coords, require):
    """A = min coordinate 0, B = min coordinate 1 (ties broken by the other coordinate)."""
    eligible = [p for p in points if require(p)]
    if len(eligible) < 2:
        return None
    l1_min = min(float(coords(p)[0]) for p in eligible)
    l2_min = min(float(coords(p)[1]) for p in eligible)
    a_choices = sorted((p for p in eligible if float(coords(p)[0]) == l1_min), key=lambda p: float(coords(p)[1]))
    b_choices = sorted((p for p in eligible if float(coords(p)[1]) == l2_min), key=lambda p: float(coords(p)[0]))
    for a in a_choices:
        for b in b_choices:
            if a is not b:
                return a, b
    return None


def _has_alpha(p, dim):
    if p.get("alpha") is None:
        return False
    eff = alpha_for_comparison(p)
    return eff is not None and len(eff) == dim


def choose_pair_extremes(points):
    """Specialist: A = lowest L1 checkpoint, B = lowest L2 checkpoint (both need alpha)."""

    def ok(p):
        obj = np.asarray(p.get("objectives", []), dtype=float)
        return obj.shape == (2,) and np.isfinite(obj).all() and _has_alpha(p, 2)

    return _extremes(points, lambda p: p["objectives"], ok)


def choose_pair_generalist_extremes(points):
    """Generalist: A = min mean BCE hadir, B = min mean BCE tidak hadir (2-D projection)."""

    def ok(p):
        xy = np.asarray(p.get("xy", []), dtype=float)
        obj = np.asarray(p.get("objectives", []), dtype=float)
        return (
            xy.shape == (2,)
            and np.isfinite(xy).all()
            and obj.shape == (N_CLASSES,)
            and np.isfinite(obj).all()
            and _has_alpha(p, N_CLASSES)
        )

    eligible = [p for p in points if ok(p)]
    if len(eligible) < 2:
        return None, "Kurang dari dua checkpoint dengan alpha 10D"
    pair = _extremes(eligible, lambda p: p["xy"], lambda p: True)
    if pair is None:
        return None, "Minimum kedua sumbu hanya dicapai checkpoint yang sama"
    return pair, "A=min BCE hadir; B=min BCE tidak hadir (proyeksi 2D)"


def choose_pair_famo_mgda(points, width, allow_fallback=True):
    """Specialist (nov/87): adjacent FAMO/MGDA pair on the front, effective-alpha gap > width."""
    front = [p for p in points if not any(dominates(q, p) for q in points if q is not p)]
    eligible = sorted(
        (p for p in front if p["name"] in ("FAMO", "MGDA") and alpha_for_comparison(p) is not None),
        key=lambda p: p["xy"][0],
    )
    pairs = [
        (a, b)
        for a, b in zip(eligible, eligible[1:])
        if a["name"] != b["name"]
        and a["xy"][0] < b["xy"][0]
        and a["xy"][1] > b["xy"][1]
        and abs(float(alpha_for_comparison(a)[0] - alpha_for_comparison(b)[0])) > width
    ]
    if pairs:
        return max(pairs, key=lambda ab: np.linalg.norm(ab[0]["xy"] - ab[1]["xy"]))
    if not allow_fallback:
        return None
    candidates = [p for p in points if p["name"] in ("MGDA", "FAMO") and alpha_for_comparison(p) is not None]
    fallbacks = [(a, b) for a in candidates for b in candidates if a["name"] == "FAMO" and b["name"] == "MGDA"]
    if not fallbacks:
        return None
    return max(
        fallbacks,
        key=lambda ab: (
            float(np.max(np.abs(alpha_for_comparison(ab[0]) - alpha_for_comparison(ab[1])))),
            float(np.linalg.norm(ab[0]["xy"] - ab[1]["xy"])),
        ),
    )


def choose_pair_generalist_famo_mgda(points, allow_fallback=True):
    """Generalist (nov/87): FAMO-MGDA pair on the 10-D front with a trade-off and alpha gap."""
    front = [p for p in points if not any(dominates(q, p) for q in points if q is not p)]

    def candidates(ps, tradeoff_only):
        ef = [
            p
            for p in ps
            if p["name"] in ("FAMO", "MGDA")
            and alpha_for_comparison(p) is not None
            and len(alpha_for_comparison(p)) == N_CLASSES
        ]
        found = []
        for a in ef:
            for b in ef:
                if a["name"] != "FAMO" or b["name"] != "MGDA":
                    continue
                da, db = np.asarray(a["objectives"]), np.asarray(b["objectives"])
                tradeoff = bool(np.any(da < db) and np.any(da > db))
                ad = float(np.max(np.abs(alpha_for_comparison(a) - alpha_for_comparison(b))))
                if ad > 1e-8 and (tradeoff or not tradeoff_only):
                    found.append((a, b, ad, float(np.linalg.norm(da - db))))
        return found

    pairs = candidates(front, tradeoff_only=True)
    if pairs:
        a, b, _, _ = max(pairs, key=lambda t: (t[2], t[3]))
        return (a, b), "front kandidat 10D: FAMO–MGDA (trade-off)"
    if allow_fallback:
        pairs = candidates(points, tradeoff_only=False)
        if pairs:
            a, b, _, _ = max(pairs, key=lambda t: (t[2], t[3]))
            return (a, b), "fallback: bukan jaminan front Pareto 10D"
    return None, "Tidak ada pasangan FAMO–MGDA dengan alpha efektif berbeda"


def choose_pair(rt, points, class_id=None):
    """Dispatch on cfg.pair_strategy. Returns (pair or None, description)."""
    strategy = rt.cfg.pair_strategy
    if class_id is None:
        if strategy == "extremes":
            return choose_pair_generalist_extremes(points)
        return choose_pair_generalist_famo_mgda(points)
    if strategy == "extremes":
        return choose_pair_extremes(points), "Specialist: ekstrem L1/L2"
    return choose_pair_famo_mgda(points, rt.cfg.width), "Specialist: FAMO–MGDA front"


# ---------------------------------------------------------------------------------------
# Candidate generators: (rt, model, left, right, round_id, rng, train, valid, class_id)
# ---------------------------------------------------------------------------------------


def _midpoint_refine_candidate(
    rt, model, left, right, round_id, rng, train, valid, class_id=None, refine_method=None, use_effective=False
):
    """Midpoint -> fixed weighted-sum phase -> optional MGDA/FAMO re-exploration (no reset)."""
    cfg = rt.cfg
    if refine_method not in (None, "MGDA", "FAMO"):
        raise ValueError("refine_method harus None, MGDA, atau FAMO.")
    parent = (left, right)[round_id % 2]
    model.load_state_dict(parent["state"])
    left_alpha = alpha_for_comparison(left) if use_effective else left["alpha"]
    right_alpha = alpha_for_comparison(right) if use_effective else right["alpha"]
    if left_alpha is None or right_alpha is None:
        raise ValueError("Parent midpoint tidak memiliki alpha yang diperlukan.")
    alpha_mid = normalize_alpha((np.asarray(left_alpha) + np.asarray(right_alpha)) / 2)
    weight = torch.as_tensor(alpha_mid, device=rt.device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    # Fase 1: bentuk titik tengah dengan alpha tetap.
    for _ in range(cfg.steps):
        ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
        train_step(rt, model, optimizer, (train[0][ids], train[1][ids]), "Alfa tengah", alpha=weight, class_id=class_id)

    if use_effective:
        name = "Alfa tengah efektif FAMO-MGDA + MGDA"
    elif refine_method is None:
        name = "Alfa tengah"
    else:
        name = f"Alfa tengah + {refine_method}"
    if refine_method is None:
        cp = checkpoint(rt, model, name, valid, alpha_mid, class_id=class_id)
        cp["alpha_midpoint"] = alpha_mid.copy()
        cp["alpha_midpoint_source"] = "raw"
        return cp

    # Fase 2: refinement multiobjektif mulai dari hasil fase 1, TANPA reset.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    famo = None
    if refine_method == "FAMO":
        famo = FAMO(len(alpha_mid), rt.device, rt)
        with torch.no_grad():
            famo.w.copy_(weight.clamp_min(1e-8).log())
    raw_recent = deque(maxlen=cfg.alpha_window)
    effective_recent = deque(maxlen=cfg.alpha_window)
    for _ in range(cfg.midpoint_refine_steps):
        ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
        raw = train_step(
            rt, model, optimizer, (train[0][ids], train[1][ids]), refine_method, famo=famo, class_id=class_id
        )
        if raw is not None:
            raw_recent.append(raw)
            effective_recent.append(famo.last_effective.copy() if famo is not None else raw)
    final_raw = np.mean(raw_recent, axis=0) if raw_recent else alpha_mid
    final_effective = np.mean(effective_recent, axis=0) if effective_recent else alpha_mid
    cp = checkpoint(rt, model, name, valid, final_raw, class_id=class_id, alpha_effective=final_effective)
    cp["alpha_midpoint"] = alpha_mid.copy()
    cp["alpha_midpoint_source"] = "effective" if use_effective else "raw"
    cp["refine_method"] = refine_method
    return cp


def midpoint_candidate(rt, model, left, right, round_id, rng, train, valid, class_id=None):
    return _midpoint_refine_candidate(rt, model, left, right, round_id, rng, train, valid, class_id)


def midpoint_mgda_candidate(rt, model, left, right, round_id, rng, train, valid, class_id=None):
    return _midpoint_refine_candidate(rt, model, left, right, round_id, rng, train, valid, class_id, "MGDA")


def midpoint_famo_candidate(rt, model, left, right, round_id, rng, train, valid, class_id=None):
    return _midpoint_refine_candidate(rt, model, left, right, round_id, rng, train, valid, class_id, "FAMO")


def midpoint_effective_mgda_candidate(rt, model, left, right, round_id, rng, train, valid, class_id=None):
    """Effective FAMO alpha + MGDA alpha midpoint, then MGDA again."""
    return _midpoint_refine_candidate(
        rt, model, left, right, round_id, rng, train, valid, class_id, refine_method="MGDA", use_effective=True
    )


def minres_candidate(rt, model, left, right, round_id, rng, train, valid, class_id=None):
    """One MINRES candidate from ONE checkpoint (`left`); `right` is unused.

    Predictor: solve (H_alpha + damp I) v = -(g_i - g_j) for the two most different task
    gradients (pair and sign rotate with round_id) using Hessian-vector products only, step at
    most `step_size`. Corrector: `midpoint_refine_steps` of MGDA from the shifted weights.
    """
    cfg = rt.cfg
    parent = left
    model.load_state_dict(parent["state"])
    model.eval()

    bs = min(cfg.minres_bs, len(train[1]))
    if bs < 1:
        raise ValueError("Data training kosong; MINRES tidak bisa dijalankan.")
    ids = torch.randint(len(train[1]), (bs,), generator=rng)
    losses = head_losses(rt, model, (train[0][ids], train[1][ids]), class_id=class_id)
    params = list(model.parameters())

    G = flat_grads(rt, losses, params).detach()
    if len(G) < 2 or not torch.isfinite(G).all():
        print("MINRES: jumlah tugas kurang dari 2 atau gradien tidak valid.")
        return None
    alpha = mgda_weights(G).detach()
    if not torch.isfinite(alpha).all():
        print("MINRES: alpha MGDA tidak valid.")
        return None

    # Pasangan objective dengan gradien paling berbeda; ronde ganjil membalik tanda,
    # tiap dua ronde mencoba pasangan berikutnya.
    pairs = []
    for i in range(len(G)):
        for j in range(i + 1, len(G)):
            distance = float(torch.linalg.vector_norm(G[i] - G[j]).item())
            if np.isfinite(distance):
                pairs.append((distance, i, j))
    pairs.sort(key=lambda item: item[0], reverse=True)
    if not pairs or pairs[0][0] <= 1e-12:
        print("MINRES: semua gradien tugas hampir sama; tidak ada arah ekspansi.")
        return None
    _, i, j = pairs[(round_id // 2) % len(pairs)]
    if round_id % 2 == 1:
        i, j = j, i

    rhs = (-(G[i] - G[j])).detach().cpu().double().numpy()
    if not np.isfinite(rhs).all() or np.linalg.norm(rhs) <= 1e-12:
        print("MINRES: ruas kanan persamaan nol/tidak valid.")
        return None

    # create_graph=True: gradien diturunkan lagi untuk Hessian-vector product.
    rt.work["gradient_calls"] += 1
    grad_parts = torch.autograd.grad(alpha @ losses, params, create_graph=True, allow_unused=True)
    gradient = torch.cat(
        [(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grad_parts, params)]
    )

    def multiply(vector):
        v = torch.as_tensor(vector, device=rt.device, dtype=gradient.dtype)
        rt.work["hvp_calls"] += 1
        hv = torch.autograd.grad(gradient, params, grad_outputs=v, retain_graph=True, allow_unused=True)
        result = (
            torch.cat([(h if h is not None else torch.zeros_like(p)).reshape(-1) for h, p in zip(hv, params)])
            + cfg.damp * v
        )
        return result.detach().cpu().double().numpy()

    operator = LinearOperator((len(rhs), len(rhs)), matvec=multiply, dtype=np.float64)
    tolerance_name = "rtol" if "rtol" in inspect.signature(minres).parameters else "tol"
    direction, info = minres(operator, rhs, maxiter=cfg.minres_iters, **{tolerance_name: 1e-3})

    residual = np.linalg.norm(multiply(direction) - rhs) / max(np.linalg.norm(rhs), 1e-12)
    direction_norm = np.linalg.norm(direction)
    print(f"MINRES ronde {round_id + 1}: tugas {i + 1} vs {j + 1} | info={info} | residu={residual:.4f}", flush=True)
    if (
        info < 0
        or not np.isfinite(residual)
        or residual >= 1.0
        or not np.isfinite(direction_norm)
        or direction_norm <= 1e-12
    ):
        print("MINRES: arah numerik tidak layak; kandidat tidak dibuat.")
        return None

    # Predictor: geser bobot maksimal STEP_SIZE.
    delta = torch.as_tensor(direction, device=rt.device, dtype=gradient.dtype)
    delta = delta * (cfg.step_size / delta.norm().clamp(min=cfg.step_size))
    offset = 0
    with torch.no_grad():
        for param in params:
            size = param.numel()
            param.add_(delta[offset : offset + size].view_as(param))
            offset += size

    # Corrector: MGDA dari bobot yang SUDAH bergeser (jangan muat ulang parent).
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    recent_alpha = deque(maxlen=cfg.alpha_window)
    for _ in range(cfg.midpoint_refine_steps):
        batch_ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
        raw = train_step(rt, model, optimizer, (train[0][batch_ids], train[1][batch_ids]), "MGDA", class_id=class_id)
        if raw is not None:
            recent_alpha.append(raw)
    final_alpha = np.mean(recent_alpha, axis=0) if recent_alpha else alpha.cpu().numpy()
    cp = checkpoint(rt, model, "MINRES", valid, final_alpha, class_id=class_id)
    cp["minres_parent"] = parent["name"]
    cp["minres_objectives"] = (int(i), int(j))
    cp["minres_info"] = int(info)
    cp["minres_residual"] = float(residual)
    cp["minres_refine_steps"] = cfg.midpoint_refine_steps
    return cp


EXPANSIONS = {
    "MINRES": minres_candidate,
    "Alfa tengah": midpoint_candidate,
    "Alfa tengah + MGDA": midpoint_mgda_candidate,
    "Alfa tengah + FAMO": midpoint_famo_candidate,
    "Alfa tengah efektif FAMO-MGDA + MGDA": midpoint_effective_mgda_candidate,
}


# ---------------------------------------------------------------------------------------
# Expansion loop
# ---------------------------------------------------------------------------------------


def run_expand(rt, pair, method, initial, pool, train, valid, class_id=None):
    """Run expansion rounds for one method. Returns (points, seconds, stop reason).

    MINRES starts from the best-minimax MGDA checkpoint (pair not needed) and continues from
    the best archive point. Midpoint methods need a pair and update it per `pair_strategy`.
    """
    cfg = rt.cfg
    generate = EXPANSIONS[method]
    if not pool:
        return [], 0.0, "Pool exploration kosong"

    is_minres = method == "MINRES"
    if is_minres:
        seeds = [
            p
            for p in pool
            if p.get("name") == "MGDA" and alpha_for_comparison(p) is not None and np.isfinite(p["score"])
        ]
        if not seeds:
            seeds = [p for p in pool if alpha_for_comparison(p) is not None and np.isfinite(p["score"])]
        if not seeds:
            return [], 0.0, "MINRES: tidak ada checkpoint exploration yang valid"
        left = right = min(seeds, key=lambda p: p["score"])
        print("  MINRES mulai dari:", left["name"], "| minimax valid:", round(float(left["score"]), 6), flush=True)
    else:
        if pair is None:
            return [], 0.0, "Tidak ada dua checkpoint ekstrem berbeda dengan alpha"
        left, right = pair

    model = deepcopy(initial)
    rng = torch.Generator().manual_seed(cfg.seed + 1 + (class_id if class_id is not None else 0))
    points = []
    best = min(p["score"] for p in pool)
    stale = 0
    reason = "Batas ronde"
    begin = time.perf_counter()

    for r in range(cfg.rounds):
        if r > 0 and (best <= cfg.target or stale >= cfg.patience):
            reason = "Target tercapai" if best <= cfg.target else "Skor belum membaik"
            break
        if r > 0 and time.perf_counter() - begin >= cfg.seconds:
            reason = "Batas waktu (dicek antar-ronde)"
            break
        if r > 0 and not is_minres:
            if method == "Alfa tengah efektif FAMO-MGDA + MGDA":
                alpha_a, alpha_b = alpha_for_comparison(left), alpha_for_comparison(right)
            else:
                alpha_a, alpha_b = left.get("alpha"), right.get("alpha")
            if alpha_a is None or alpha_b is None:
                reason = "Alpha pasangan tidak tersedia"
                break
            if np.max(np.abs(np.asarray(alpha_a) - np.asarray(alpha_b))) <= cfg.width:
                reason = "Interval alfa kecil"
                break

        try:
            new = generate(rt, model, left, right, r, rng, train, valid, class_id=class_id)
        except (RuntimeError, ValueError, FloatingPointError, MemoryError) as err:
            reason = f"Gagal {type(err).__name__}: {str(err)[:180]}"
            print("Peringatan expansion:", reason)
            break
        if new is None:
            reason = "Langkah numerik gagal"
            break

        points.append(new)
        stale = 0 if new["score"] < best else stale + 1
        best = min(best, new["score"])
        archive = list(pool) + points

        if is_minres:
            eligible = [p for p in archive if alpha_for_comparison(p) is not None and np.isfinite(p["score"])]
            if eligible:
                left = right = min(eligible, key=lambda p: p["score"])
            continue

        if cfg.pair_strategy == "famo_mgda_front":
            # Bisection-style: the new candidate replaces the worse endpoint.
            if left["score"] <= right["score"]:
                right = new
            else:
                left = new
            continue

        # 'extremes': re-select A=min L1 and B=min L2 from exploration + expansion.
        updated_pair, pair_status = choose_pair(rt, archive, class_id)
        if updated_pair is None:
            reason = f"Tidak ada dua ekstrem berbeda: {pair_status}"
            break
        left, right = updated_pair

    return points, time.perf_counter() - begin, reason


def timed_expand(rt, pair, method, initial, pool, train, valid, class_id=None):
    """run_expand plus cost; returns ((points, seconds, reason), cost)."""
    (extra, _, reason), cost = rt.timed(run_expand, rt, pair, method, initial, pool, train, valid, class_id=class_id)
    return (extra, cost["seconds"], reason), cost
