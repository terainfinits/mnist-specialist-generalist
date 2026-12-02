"""Pareto exploration: PCGrad / MGDA / FAMO from the same init, one checkpoint per epoch."""

from __future__ import annotations

import random
import time
from collections import deque
from copy import deepcopy

import numpy as np
import torch

from ..data import CLASS_NAMES, N_CLASSES
from ..losses import evaluate, head_losses
from ..mtl import FAMO, train_step


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def normalize_alpha(alpha):
    if alpha is None:
        return None
    a = np.asarray(alpha, dtype=np.float32).copy()
    if a.ndim != 1 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Alpha harus vektor finite non-negatif.")
    total = float(a.sum())
    if total <= 0:
        raise ValueError("Jumlah bobot alpha harus positif.")
    return a / total


def checkpoint(rt, model, name, valid, alpha=None, class_id=None, alpha_effective=None):
    """Validation snapshot with raw alpha AND effective gradient coefficients.

    score = max of the validation objectives (minimax BCE); state is a CPU copy.
    """
    objectives, xy = evaluate(rt, model, valid, class_id=class_id, return_components=True)
    raw = normalize_alpha(alpha)
    eff = normalize_alpha(alpha_effective if alpha_effective is not None else raw)
    return dict(
        name=name,
        xy=xy,
        objectives=objectives,
        score=float(np.max(objectives)),
        alpha=raw,
        alpha_effective=eff,
        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
    )


def dominates(a, b):
    """a dominates b over all available objectives (2 or 10)."""
    a_obj = np.asarray(a["objectives"])
    b_obj = np.asarray(b["objectives"])
    return bool(np.all(a_obj <= b_obj) and np.any(a_obj < b_obj))


def alpha_for_comparison(point):
    """Only effective gradient coefficients are comparable across methods."""
    alpha = point.get("alpha_effective")
    return normalize_alpha(alpha if alpha is not None else point.get("alpha"))


def explore(rt, initial, method, train, valid, class_id=None):
    """Independent exploration from a shared init; FAMO stores raw and effective alpha."""
    cfg = rt.cfg
    set_seed(cfg.seed + (class_id if class_id is not None else 0))
    model = deepcopy(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    n_tasks = N_CLASSES if class_id is None else 2
    famo = FAMO(n_tasks, rt.device, rt) if method == "FAMO" else None
    history = []
    label = "Generalis" if class_id is None else CLASS_NAMES[class_id]
    for epoch in range(cfg.epochs):
        start_epoch = time.perf_counter()
        recent_raw = deque(maxlen=cfg.alpha_window)
        recent_effective = deque(maxlen=cfg.alpha_window)
        batches = torch.randperm(len(train[1])).split(cfg.bs)
        print(f"[{label}] {method} epoch {epoch + 1}/{cfg.epochs} ({len(batches)} batch)", flush=True)
        for batch_no, ids in enumerate(batches, 1):
            raw = train_step(rt, model, optimizer, (train[0][ids], train[1][ids]), method, famo=famo, class_id=class_id)
            if raw is not None:
                recent_raw.append(raw)
                recent_effective.append(famo.last_effective.copy() if famo is not None else raw)
            if cfg.progress_every and (batch_no % cfg.progress_every == 0 or batch_no == len(batches)):
                print(f"    batch {batch_no}/{len(batches)} | {time.perf_counter() - start_epoch:.1f}s", flush=True)
        cp = checkpoint(
            rt,
            model,
            method,
            valid,
            np.mean(recent_raw, axis=0) if recent_raw else None,
            class_id=class_id,
            alpha_effective=np.mean(recent_effective, axis=0) if recent_effective else None,
        )
        cp["epoch"] = epoch + 1
        history.append(cp)
        print(f"    selesai epoch {epoch + 1}: minimax valid={cp['score']:.5f}", flush=True)
    return history


def train_standard_baseline(rt, initial, train, valid, class_id=None):
    """Control without Pareto: mean BCE with the same EPOCHS/LR/BS/init."""
    cfg = rt.cfg
    set_seed(cfg.seed + (class_id if class_id is not None else 0))
    model = deepcopy(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        batches = torch.randperm(len(train[1])).split(cfg.bs)
        for i, ids in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            rt.work["backward_calls"] += 1
            head_losses(rt, model, (train[0][ids], train[1][ids]), class_id=class_id).mean().backward()
            rt.work["optimizer_steps"] += 1
            rt.work["model_steps"] += 1
            optimizer.step()
            if cfg.progress_every and (i % cfg.progress_every == 0 or i == len(batches)):
                print(f"    [Baseline] epoch {epoch + 1}/{cfg.epochs} batch {i}/{len(batches)}", flush=True)
        cp = checkpoint(rt, model, "Baseline tanpa Pareto", valid, class_id=class_id)
        cp["epoch"] = epoch + 1
        history.append(cp)
    return history
