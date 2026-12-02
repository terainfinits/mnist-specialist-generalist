"""Pareto front quality: hypervolume (exact 2-D, Sobol-estimated or pymoo-exact 10-D), IGD+.

A checkpoint is a dict {'objectives': array(m,), 'state': state_dict, ...}. All methods in one
evaluator share scale, reference point and (when estimating) Sobol samples, so delta-HV values
are comparable within one model/run -- not across classes or seeds.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from ..tracking import WORK_KEYS


def objective_matrix(points, m):
    """List of checkpoints -> N x m matrix (specialist m=2, generalist m=10)."""
    a = np.asarray([p["objectives"] for p in points], dtype=np.float64).reshape(-1, m)
    if not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("BCE harus finite dan non-negatif")
    return a


def nd_matrix(a):
    """Unique rows that are not dominated by any other row (minimisation)."""
    a = np.unique(a, axis=0)
    keep = [not np.any(np.all(a <= x, axis=1) & np.any(a < x, axis=1)) for x in a]
    return a[np.asarray(keep, dtype=bool)]


def exact_hv_2d(a, ref):
    total, top = 0.0, ref[1]
    for x, y in a[np.argsort(a[:, 0])]:
        if y < top:
            total += (ref[0] - x) * (top - y)
            top = y
    return float(total)


class ParetoEvaluator:
    """One instance per specialist/generalist; every method uses the same scale and reference."""

    def __init__(self, points, m, hv_seed=123, hv_power=16, hv_exact_high_dim=False, fixed_scale=None):
        a = objective_matrix(points, m)
        if len(a) == 0:
            raise ValueError("Pool referensi kosong")
        # Default: skala dari gabungan semua metode pada run ini. Untuk multi-seed, tetapkan
        # fixed_scale dari pilot/pool lintas seed.
        self.scale = np.maximum(a.max(axis=0) if fixed_scale is None else np.asarray(fixed_scale), 1e-12)
        if self.scale.shape != (m,) or not np.isfinite(self.scale).all():
            raise ValueError("Skala reference salah")
        self.ref = np.full(m, 1.1)
        self.m = m
        self.exact_high_dim = hv_exact_high_dim
        self.ref_front = nd_matrix(a / self.scale)
        if (a / self.scale > self.ref).any():
            raise ValueError("Reference point tidak mencakup semua kandidat; perbaiki skala global")
        self.samples = None
        self.backend = "exact-2D"
        if m > 2:
            # Sobol QMC dalam box [min global, ref]; common random numbers untuk semua metode.
            self.lower = (a / self.scale).min(axis=0)
            self.box_volume = float(np.prod(self.ref - self.lower))
            self.samples = qmc.Sobol(d=m, scramble=True, seed=hv_seed).random_base2(hv_power)
            self.samples = self.lower + self.samples * (self.ref - self.lower)
            self.backend = f"Sobol-2^{hv_power}"
            if hv_exact_high_dim:
                from pymoo.indicators.hv import HV

                self.exact = HV(ref_point=self.ref)
                self.backend = "pymoo-exact"

    def metrics(self, points):
        a = objective_matrix(points, self.m) / self.scale
        if len(a) == 0:
            return dict(hv=0.0, igd_plus=None, nd_count=0)
        if (a > self.ref).any():
            raise ValueError("Kandidat melewati reference point")
        front = nd_matrix(a)
        if self.m == 2:
            hv = exact_hv_2d(front, self.ref)
        elif self.exact_high_dim:
            hv = float(self.exact(front))
        else:
            covered = np.zeros(len(self.samples), dtype=bool)
            for p in front:
                covered |= np.all(self.samples >= p, axis=1)
            hv = self.box_volume * covered.mean()
        # IGD+ terhadap front referensi empiris gabungan metode (bukan front global).
        igd = np.linalg.norm(np.maximum(front[None, :, :] - self.ref_front[:, None, :], 0), axis=2).min(axis=1).mean()
        return dict(hv=float(hv), igd_plus=float(igd), nd_count=len(front))

    def new_nd(self, base, extra):
        """Count objective points that are new, unique and non-dominated against base+extra."""
        old = objective_matrix(base, self.m)
        new = objective_matrix(extra, self.m)
        front = nd_matrix(np.concatenate([old, new]))
        return sum(not np.any(np.all(old == p, axis=1)) for p in front)


def sum_cost(costs):
    return {k: sum(c.get(k, 0) for c in costs) for k in ["seconds", *WORK_KEYS]}


def report_pareto(rt, prefix, baseline, paths, pool, results, costs, extra_groups=None, fixed_scale=None):
    """HV, delta-HV, IGD+, ND count, cost and status per method -> <prefix>_pareto.csv.

    paths: method -> checkpoints; results: method -> (extra, seconds, status).
    """
    cfg = rt.cfg
    extra_groups = extra_groups or {}
    all_points = baseline + pool + [p for ps, _, _ in results.values() for p in ps]
    all_points += [p for ps, _, _ in extra_groups.values() for p in ps]
    m = len(all_points[0]["objectives"])
    ev = ParetoEvaluator(all_points, m, cfg.hv_seed, cfg.hv_power, cfg.hv_exact_high_dim, fixed_scale=fixed_scale)
    rows = []

    def add(name, stage, ps, base=None, reason="", cost=None, status="ok"):
        combined = ps if base is None else base + ps
        met = ev.metrics(combined)
        delta = None if base is None else met["hv"] - ev.metrics(base)["hv"]
        ref_hv = None if base is None else ev.metrics(base)["hv"]
        new_count = None if base is None else ev.new_nd(base, ps)
        cost = cost or {}
        row = dict(
            method=name,
            stage=stage,
            status=status,
            reason=reason,
            objectives=m,
            hv_backend=ev.backend,
            scale=ev.scale.tolist(),
            reference=ev.ref.tolist(),
            candidates=len(ps),
            **met,
            delta_hv=delta,
            delta_hv_pct=100 * delta / ref_hv if ref_hv else None,
            new_nd=new_count,
            success_rate=new_count / len(ps) if base is not None and ps else None,
            **cost,
        )
        sec = cost.get("seconds", 0)
        row["delta_hv_per_second"] = delta / sec if delta is not None and sec > 0 else None
        rows.append(row)
        print(
            f"{name:43s} HV={met['hv']:.7g} | ΔHV={delta if delta is not None else '-'} | "
            f"ND={met['nd_count']} | {status}"
        )

    if baseline:
        add("Baseline", "baseline", baseline, cost=costs.get("Baseline"))
    for name, ps in paths.items():
        add(name, "exploration", ps, cost=costs.get(name))
    add("Gabungan exploration", "exploration", pool, cost=sum_cost([costs.get(k, {}) for k in paths]))
    for name, (ps, seconds, reason) in results.items():
        if name == "Tanpa expand":
            continue
        add(
            name,
            "expansion",
            ps,
            base=pool,
            reason=reason,
            cost=costs.get("Expansion " + name, {"seconds": seconds}),
            status="ok" if ps else "tidak ada kandidat",
        )
    archive = pool + [p for name, (ps, _, _) in results.items() if not name.startswith("Kontrol expansion") for p in ps]
    for name, (ps, cost, reason) in extra_groups.items():
        add(
            name,
            "refinement",
            ps,
            base=archive,
            reason=reason,
            cost=cost,
            status="ok" if ps else "tidak ada kandidat lolos",
        )
    rt.save_rows(prefix + "_pareto.csv", rows)
    return rows, ev
