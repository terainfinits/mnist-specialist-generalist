"""Multi-objective losses.

- Specialist: 2 objectives = BCE of (kelas target hadir, kelas target tidak hadir).
- Generalist: 10 objectives = per-class mean BCE of its (hadir, tidak hadir) logits. The 2-D
  projection (mean BCE hadir vs tidak hadir over all classes) is for plots only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .data import N_CLASSES, prep


def loss_components(rt, model, batch, class_id=None):
    """Return (task losses, 2-D projection). Generalist: (10,), (2,). Specialist: (2,), (2,)."""
    images, labels = batch
    rt.work["loss_calls"] += 1
    rt.work["objective_values"] += N_CLASSES if labels.ndim == 2 else 2
    scores = model(prep(images.to(rt.device)))

    if labels.ndim == 2:
        # Generalist: 10 head x 2 logit, satu objektif per kelas (soft target saat training,
        # label hard saat validasi/uji).
        present = labels.to(device=rt.device, dtype=scores.dtype)
        assert scores.ndim == 3 and scores.shape[1:] == (N_CLASSES, 2)
        targets = torch.stack([present, 1.0 - present], dim=2)
        bce = F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
        return bce.mean(dim=(0, 2)), bce.mean(dim=(0, 1))

    if class_id is None:
        raise ValueError("Specialist membutuhkan class_id eksplisit (0..9).")
    positive = labels.to(rt.device) == int(class_id)
    targets = torch.stack([positive, ~positive], dim=1).to(scores.dtype)
    bce = F.binary_cross_entropy_with_logits(scores, targets, reduction="none")
    objectives = bce.mean(dim=0)
    return objectives, objectives


def head_losses(rt, model, batch, class_id=None):
    """Objective tensor: (2,) Specialist or (10,) Generalist."""
    return loss_components(rt, model, batch, class_id=class_id)[0]


@torch.no_grad()
def evaluate(rt, model, data, class_id=None, return_components=False):
    """Batch-size-weighted objectives and 2-D projection over a whole split.

    Returns the projection by default; `return_components=True` gives (objectives, xy).
    """
    previous_mode = model.training
    model.eval()
    try:
        objective_sum = None
        projection_sum = torch.zeros(2, device=rt.device)
        n_total = 0
        for images, labels in zip(*(v.split(rt.cfg.bs) for v in data)):
            objectives, xy = loss_components(rt, model, (images, labels), class_id)
            if objective_sum is None:
                objective_sum = torch.zeros_like(objectives)
            objective_sum += len(labels) * objectives
            projection_sum += len(labels) * xy
            n_total += len(labels)
        if n_total == 0:
            raise ValueError("Dataset evaluasi kosong.")
        objective_array = (objective_sum / n_total).cpu().numpy()
        xy_array = (projection_sum / n_total).cpu().numpy()
        return (objective_array, xy_array) if return_components else xy_array
    finally:
        model.train(previous_mode)
