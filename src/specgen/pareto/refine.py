"""Post-Pareto selective refinement of the generalist (nov/84 cells 46-47).

Modes: head-only (freeze backbone and other heads), backbone-only mean/MGDA (freeze all heads),
constrained trade-off (MGDA protects 10-k objectives), joint controls. Candidates are accepted on
VALIDATION only; frozen parameters are verified via state_dict comparison.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from ..losses import head_losses
from ..mtl import flat_grads, mgda_weights
from .explore import checkpoint


def model_from_point(initial, point):
    model = deepcopy(initial)
    model.load_state_dict(point["state"])
    return model


def set_trainable(model, mode, heads=()):
    """Freeze according to mode; return the parameters that may be updated."""
    model.requires_grad_(False)
    if mode.startswith("joint"):
        model.requires_grad_(True)
    elif mode == "head":
        for i in heads:
            model.heads[i].requires_grad_(True)
    elif mode in ("backbone_mean", "backbone_mgda", "tradeoff"):
        model.backbone.requires_grad_(True)
    else:
        raise ValueError(mode)
    model.train()
    if mode == "head":
        model.backbone.eval()
    return [p for p in model.parameters() if p.requires_grad]


def verify_freeze(before, after, mode, heads):
    """Names of tensors that changed; asserts frozen ones did not (buffers included)."""
    changed = [k for k, v in before["state"].items() if not torch.equal(v, after["state"][k])]
    if mode == "head":
        allowed = tuple(f"heads.{i}." for i in heads)
        assert all(k.startswith(allowed) for k in changed), changed
    elif not mode.startswith("joint"):
        assert all(k.startswith("backbone.") for k in changed), changed
    return changed


def loss_changes(old, new, atol):
    """Statistics of per-head loss change (positive diff = loss went down)."""
    old, new = np.asarray(old), np.asarray(new)
    diff = old - new
    relative = diff / np.maximum(old, 1e-12)
    return dict(
        mean_before=float(old.mean()),
        mean_after=float(new.mean()),
        max_before=float(old.max()),
        max_after=float(new.max()),
        improved=int((diff > atol).sum()),
        degraded=int((diff < -atol).sum()),
        unchanged=int((np.abs(diff) <= atol).sum()),
        max_degradation=float(np.maximum(-relative, 0).max()),
        pareto_improvement=bool((diff >= -atol).all() and (diff > atol).any()),
        relative=relative,
    )


def select_refinement(cfg, source, candidates, mode, heads=(), k=0):
    """Return (accepted candidates, best by mean validation loss or None)."""
    atol = cfg.refine_atol
    old = np.asarray(source["objectives"])
    good = []
    for p in candidates:
        new = np.asarray(p["objectives"])
        s = loss_changes(old, new, atol)
        if mode == "head":
            others = [i for i in range(len(old)) if i not in heads]
            ok = (
                np.all(np.abs(old[others] - new[others]) <= atol)
                and np.all(old[list(heads)] - new[list(heads)] >= -atol)
                and np.any(old[list(heads)] - new[list(heads)] > atol)
            )
        elif mode == "backbone_mgda":
            ok = s["improved"] == len(old) if cfg.refine_require_all else s["pareto_improvement"]
        elif mode == "tradeoff":
            # Maks k head stagnan ATAU memburuk.
            ok = (
                s["improved"] >= len(old) - k
                and s["max_degradation"] <= cfg.refine_max_degradation
                and new.mean() < old.mean()
            )
        else:
            ok = True  # Kontrol dilaporkan apa adanya.
        if ok:
            good.append(p)
    return good, min(good, key=lambda p: np.mean(p["objectives"])) if good else None


def refine_step(rt, model, optimizer, batch, mode, heads, k):
    model.train()
    if mode == "head":
        model.backbone.eval()
    optimizer.zero_grad(set_to_none=True)
    losses = head_losses(rt, model, batch)
    if mode == "head":
        loss = losses[list(heads)].mean()
    elif mode in ("backbone_mgda", "tradeoff", "joint_mgda"):
        G = flat_grads(rt, losses, list(model.backbone.parameters())).detach()
        if mode == "tradeoff":
            # Heuristik: k objective paling bertentangan dengan arah mean gradient tidak dilindungi.
            protected = torch.argsort(G @ G.mean(dim=0))[k:]
        else:
            protected = torch.arange(len(losses), device=losses.device)
        alpha = mgda_weights(G[protected]).detach()
        loss = alpha @ losses[protected]
    else:
        loss = losses.mean()
    rt.work["backward_calls"] += 1
    loss.backward()
    rt.work["optimizer_steps"] += 1
    rt.work["model_steps"] += 1
    optimizer.step()


def run_refinement(rt, initial, source, train, valid, mode, name, heads=(), k=0, steps=None, lr=None, weight_decay=0.0):
    """Checkpoint every refine_every steps from an identical source, same batch RNG."""
    cfg = rt.cfg
    steps = cfg.refine_steps if steps is None else steps
    model = model_from_point(initial, source)
    params = set_trainable(model, mode, heads)
    optimizer = torch.optim.AdamW(params, lr=cfg.refine_lr if lr is None else lr, weight_decay=weight_decay)
    rng = torch.Generator().manual_seed(cfg.seed + 101)
    history = []

    def loop():
        for step in range(1, steps + 1):
            ids = torch.randint(len(train[1]), (cfg.bs,), generator=rng)
            refine_step(rt, model, optimizer, (train[0][ids], train[1][ids]), mode, heads, k)
            if step % cfg.refine_every == 0 or step == steps:
                cp = checkpoint(rt, model, name, valid)
                cp["step"] = step
                cp["changed_parameters"] = verify_freeze(source, cp, mode, heads)
                history.append(cp)

    _, cost = rt.timed(loop)
    accepted, best = select_refinement(cfg, source, history, mode, heads, k)
    print(f"{name}: {len(accepted)}/{len(history)} kandidat lolos | {cost['seconds']:.2f}s")
    return dict(name=name, mode=mode, heads=list(heads), k=k, history=history, accepted=accepted, best=best, cost=cost)


def backbone_diagnostics(rt, initial, point, data):
    """Cosine conflict and MGDA stationarity residual of the mean backbone gradient on a probe."""
    cfg = rt.cfg
    model = model_from_point(initial, point)
    set_trainable(model, "backbone_mgda")
    model.eval()
    n = min(cfg.diagnostic_n, len(data[1]))
    params = list(model.backbone.parameters())
    G = None
    for start in range(0, n, cfg.bs):
        batch = tuple(x[start : min(start + cfg.bs, n)] for x in data)
        g = flat_grads(rt, head_losses(rt, model, batch), params).detach() * len(batch[1]) / n
        G = g if G is None else G + g
    norms = G.norm(dim=1)
    normalized = G / norms.clamp_min(1e-12)[:, None]
    cosine = normalized @ normalized.T
    ix = torch.triu_indices(len(G), len(G), 1, device=G.device)
    pair = cosine[ix[0], ix[1]]
    a = mgda_weights(G).detach()
    residual = (a @ G).norm()
    return dict(
        probe_n=n,
        conflict_rate=float((pair < 0).float().mean()),
        mean_cosine=float(pair.mean()),
        stationarity_residual=float(residual),
        relative_residual=float(residual / norms.mean().clamp_min(1e-12)),
    )
