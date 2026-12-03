"""Top-down CNN refinement with a configurable gradient-sign majority."""

import numpy as np
import torch

from ..losses import head_losses
from ..mtl import flat_grads
from .explore import checkpoint
from .refine import model_from_point

NAME = "Backbone unanimous gradients"


def agreement_direction(grads, max_dissent=0):
    if not torch.isfinite(grads).all():
        raise FloatingPointError("Gradien backbone tidak finite.")
    if max_dissent < 0 or 2 * max_dissent >= len(grads):
        raise ValueError("Batas perbedaan harus menghasilkan mayoritas mutlak.")
    required = len(grads) - max_dissent
    positive = (grads > 0).sum(dim=0) >= required
    negative = (grads < 0).sum(dim=0) >= required
    mask = positive | negative
    zero = ~mask & (grads == 0).any(dim=0)
    supports = ((grads > 0) & positive) | ((grads < 0) & negative)
    direction = grads.masked_fill(~supports, 0).sum(dim=0) / supports.sum(dim=0).clamp_min(1)
    return direction, mask, positive, negative, zero


@torch.no_grad()
def try_layer(params, directions, lr, before, measure, max_dissent=0):
    originals = [p.clone() for p in params]
    accepted = False
    try:
        for attempt in range(6):
            rate = lr / 2**attempt
            for p, old, direction in zip(params, originals, directions):
                p.copy_(old - rate * direction.view_as(p))
            after = measure()
            delta = after.double() - before.double()
            if torch.isfinite(delta).all() and (delta > 0).sum() <= max_dissent and delta.sum() <= 0:
                changed = [int((p != old).sum()) for p, old in zip(params, originals)]
                accepted = True
                return rate, changed
        return 0.0, [0] * len(params)
    finally:
        if not accepted:
            for p, old in zip(params, originals):
                p.copy_(old)


def refine_agreement(rt, gen, max_dissent=0):
    cfg = rt.cfg
    source = gen.source
    model = model_from_point(gen.initial, source).eval().requires_grad_(False)
    method = NAME if max_dissent == 0 else f"Backbone gradient agreement >= {len(model.heads) - max_dissent}/{len(model.heads)}"
    layers = [(name, m) for name, m in model.backbone.named_children() if list(m.parameters())][::-1]
    generator = torch.Generator().manual_seed(cfg.seed + 101)
    history, rows, seen, hits, moved = [], [], {}, {}, {}

    def train():
        for step in range(1, cfg.refine_steps + 1):
            ids = torch.randint(len(gen.train[1]), (cfg.bs,), generator=generator)
            batch = tuple(v[ids] for v in gen.train)
            step_rows = []
            for name, layer in layers:
                layer.requires_grad_(True)
                params = list(layer.parameters())
                before = head_losses(rt, model, batch)
                grads = flat_grads(rt, before, params)
                layer.requires_grad_(False)
                directions, mask, pos, neg, zero = agreement_direction(grads, max_dissent)
                sizes = [p.numel() for p in params]
                original = [p.detach().clone() for p in params]
                rate, changes = 0.0, [0] * len(params)
                if mask.any():
                    rate, changes = try_layer(params, directions.split(sizes), cfg.refine_lr, before.detach(),
                                              lambda: head_losses(rt, model, batch), max_dissent)
                    if any(changes):
                        rt.work["optimizer_steps"] += 1
                        rt.work["model_steps"] += 1
                offset = 0
                for (kind, param), old, size, changed in zip(layer.named_parameters(), original, sizes, changes):
                    key = (name, kind)
                    sl = slice(offset, offset + size)
                    offset += size
                    active = mask[sl]
                    if key not in seen:
                        seen[key] = torch.zeros_like(active)
                        moved[key] = torch.zeros_like(active)
                        hits[key] = 0
                    seen[key] |= active
                    moved[key] |= (param != old).reshape(-1)
                    agreed = int(active.sum())
                    hits[key] += agreed
                    npos, nneg, nzero = (int(x[sl].sum()) for x in (pos, neg, zero))
                    unique = int(seen[key].sum())
                    step_rows.append(dict(method=method, max_dissent=max_dissent, step=step, layer=f"backbone.{name} {type(layer).__name__}",
                                     parameter=kind, inspected=size, positive=npos, negative=nneg, zero=nzero,
                                     mixed=size-agreed-nzero, agreed=agreed, agreed_pct=100*agreed/size,
                                     agreed_events=hits[key], inspections=step*size,
                                     frequency_pct=100*hits[key]/(step*size), unique_agreed=unique,
                                     coverage_pct=100*unique/size, changed=changed, unique_changed=int(moved[key].sum()),
                                     accepted_lr=rate))
            rows.extend(step_rows)
            summary = " | ".join(
                f"{r['layer']} {r['parameter']} {r['agreed']}/{r['inspected']} ({r['agreed_pct']:.2f}%)"
                for r in step_rows
            )
            print(f"[Kesepakatan] step {step}: {summary}")
            if step % cfg.refine_every == 0 or step == cfg.refine_steps:
                point = checkpoint(rt, model, method, gen.valid)
                point["step"] = step
                history.append(point)

    _, cost = rt.timed(train)
    suffix = f"_dissent_{max_dissent}" if max_dissent else ""
    rt.save_rows(f"generalist_gradient_agreement{suffix}.csv", rows)
    for row in rows[-len(seen):]:
        print(f"{row['layer']} {row['parameter']} | sepakat {row['agreed_events']}/{row['inspections']} "
              f"({row['frequency_pct']:.2f}%) | unik {row['unique_agreed']}/{row['inspected']} "
              f"({row['coverage_pct']:.2f}%)")
    base = source["objectives"]
    accepted = [p for p in history if np.all(p["objectives"] <= base + cfg.refine_atol)
                and p["objectives"].mean() < base.mean()]
    best = min(accepted, key=lambda p: p["objectives"].mean(), default=source)
    return dict(name=method, mode="agreement", heads=[], k=0, max_dissent=max_dissent,
                history=history, accepted=accepted, best=best, cost=cost)
