"""Multi-task gradient methods: PCGrad, MGDA (Frank-Wolfe), FAMO, and one training step."""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

from .losses import head_losses


def flat_grads(rt, losses, params):
    """Gradient matrix G: one row per objective, one column per parameter."""
    params = tuple(params)
    gs = []
    for loss in losses:
        if rt is not None:
            rt.work["gradient_calls"] += 1
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        gs.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(grads, params)]))
    return torch.stack(gs, dim=0)


def pcgrad(G):
    """Project each task gradient off conflicting ones (random order); return the summed vector."""
    T = len(G)
    out = G.clone()
    for i in range(T):
        for j in random.sample(range(T), T):
            if j == i:
                continue
            dot = (out[i] * G[j]).sum()
            if dot < 0:
                out[i] = out[i] - dot / (G[j].norm() ** 2 + 1e-12) * G[j]
    return out.sum(0)


def mgda_weights(G, iters=50):
    """Frank-Wolfe min-norm weights a on the simplex such that a @ G has small norm."""
    M = G @ G.T
    T = len(G)
    a = torch.ones(T, device=G.device) / T
    for _ in range(iters):
        i = torch.argmin(M @ a)
        e = torch.zeros_like(a)
        e[i] = 1
        d = e - a
        gamma = torch.clamp(-(d @ M @ a) / (d @ M @ d + 1e-12), 0, 1)
        a = a + gamma * d
    return a


class FAMO:
    """Fast Adaptive Multitask Optimization.

    z = softmax(w) is NOT a gradient-combination coefficient. The effective gradient coefficient
    is alpha_eff_i = (z_i / (L_i + eps)) / sum_j (z_j / (L_j + eps)).
    """

    def __init__(self, T, device, rt=None, lr=0.025, gamma=1e-3):
        self.rt = rt
        self.w = torch.zeros(T, device=device, requires_grad=True)
        self.opt = torch.optim.Adam([self.w], lr=lr, weight_decay=gamma)
        self.eps = 1e-8
        self.last_effective = None

    @torch.no_grad()
    def effective_weights(self, losses):
        z = F.softmax(self.w, dim=-1)
        weights = z / losses.detach().clamp_min(0).add(self.eps)
        return weights / weights.sum().clamp_min(1e-12)

    def weighted(self, losses):
        D = losses + self.eps
        z = F.softmax(self.w, dim=-1)
        # detach(c): gradien FAMO terhadap loss = alpha_eff @ gradien(loss).
        c = (z / D).sum().detach()
        return (D.log() * z / c).sum()

    def update(self, prev, curr):
        delta = (prev + self.eps).log() - (curr + self.eps).log()
        with torch.enable_grad():
            if self.rt is not None:
                self.rt.work["gradient_calls"] += 1
            d = torch.autograd.grad(F.softmax(self.w, dim=-1), self.w, grad_outputs=delta.detach())[0]
        self.opt.zero_grad(set_to_none=True)
        self.w.grad = d
        if self.rt is not None:
            self.rt.work["optimizer_steps"] += 1
        self.opt.step()


def _assign_flat_grad(params, flat):
    offset = 0
    for param in params:
        size = param.numel()
        param.grad = flat[offset : offset + size].view_as(param).clone()
        offset += size


def train_step(rt, model, optimizer, batch, method, famo=None, alpha=None, class_id=None):
    """One step on 2 (specialist) or 10 (generalist) tasks.

    method: 'MGDA' | 'PCGrad' | 'FAMO' | anything else = fixed weighted sum with `alpha`.
    Returns the raw alpha (numpy) used this step, or None.
    """
    model.train()
    losses = head_losses(rt, model, batch, class_id=class_id)
    optimizer.zero_grad(set_to_none=True)

    if method in ("MGDA", "PCGrad"):
        shared = list(model.backbone.parameters())
        G = flat_grads(rt, losses, shared)
        if method == "MGDA":
            alpha = mgda_weights(G).detach()
            combined = alpha @ G
            # Head dan backbone memakai alpha yang konsisten (seperti FAMO).
            rt.work["backward_calls"] += 1
            (alpha @ losses).backward()
        else:
            combined = pcgrad(G) / len(losses)
            rt.work["backward_calls"] += 1
            losses.mean().backward()  # PCGrad: head menggunakan BCE rata-rata.
        _assign_flat_grad(shared, combined)
    elif method == "FAMO":
        if famo is None:
            raise ValueError("Metode FAMO membutuhkan state FAMO.")
        alpha = F.softmax(famo.w.detach(), dim=0)  # alpha MENTAH / z, untuk ablation.
        famo.last_effective = famo.effective_weights(losses).detach().cpu().numpy()
        rt.work["backward_calls"] += 1
        famo.weighted(losses).backward()
        model.eval()
        with torch.no_grad():
            before = head_losses(rt, model, batch, class_id=class_id)
    else:
        if alpha is None or alpha.numel() != losses.numel():
            raise ValueError(f"Metode weighted sum membutuhkan {len(losses)} bobot alpha.")
        rt.work["backward_calls"] += 1
        (alpha @ losses).backward()

    rt.work["optimizer_steps"] += 1
    rt.work["model_steps"] += 1
    optimizer.step()
    if method == "FAMO":
        with torch.no_grad():
            after = head_losses(rt, model, batch, class_id=class_id)
        famo.update(before, after)
        model.train()
    return None if alpha is None else alpha.detach().cpu().numpy()
