"""Classification metrics on HARD labels (no scikit-learn dependency).

Specialist: binary 'class c present' from sigmoid(logit_hadir) >= threshold.
Generalist: multi-label over 10 classes (Hamming + exact-match accuracy, micro/macro/weighted
P/R/F1, per-class AUC/AP). Each method picks its checkpoint on VALIDATION; test is reported after.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from .data import CLASS_NAMES, prep
from .losses import evaluate
from .pareto.explore import alpha_for_comparison


def _safe_div(num, den):
    return float(num / den) if den else 0.0


def _binary_ranking_metrics(truth, probability):
    """ROC-AUC via average ranks (ties = 0.5) and average precision over unique thresholds."""
    y = np.asarray(truth, dtype=bool)
    p = np.asarray(probability, dtype=np.float64)
    pos, neg = int(y.sum()), int((~y).sum())
    if not np.isfinite(p).all():
        raise ValueError("Probabilitas prediksi tidak finite.")
    if not pos or not neg:
        return float("nan"), float("nan") if not pos else 1.0
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    ends = np.r_[np.flatnonzero(sorted_p[1:] != sorted_p[:-1]), len(p) - 1]
    begin = 0
    for end in ends:
        ranks[order[begin : end + 1]] = (begin + end + 2) / 2
        begin = end + 1
    auc = float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))
    desc = np.argsort(-p, kind="stable")
    pp, yy = p[desc], y[desc]
    ends = np.r_[np.flatnonzero(pp[1:] != pp[:-1]), len(pp) - 1]
    tp_at = np.cumsum(yy)[ends]
    ap = float(np.sum((np.diff(np.r_[0, tp_at]) / pos) * (tp_at / (ends + 1))))
    return auc, ap


def _binary_metrics(truth, probability, threshold=0.5):
    y = np.asarray(truth, dtype=bool).reshape(-1)
    p = np.asarray(probability, dtype=np.float64).reshape(-1)
    pred = p >= threshold
    tp, tn = int(np.sum(pred & y)), int(np.sum(~pred & ~y))
    fp, fn = int(np.sum(pred & ~y)), int(np.sum(~pred & y))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    auc, ap = _binary_ranking_metrics(y, p)
    return dict(
        accuracy=_safe_div(tp + tn, len(y)),
        precision=precision,
        recall=recall,
        f1=f1,
        specificity=specificity,
        balanced_accuracy=(recall + specificity) / 2,
        roc_auc=auc,
        average_precision=ap,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        support=int(y.sum()),
        n_samples=len(y),
    )


@torch.no_grad()
def classification_metrics(rt, model, data, class_id=None, threshold=None):
    threshold = rt.cfg.eval_threshold if threshold is None else threshold
    bs = rt.cfg.bs
    was_training = model.training
    model.eval()
    probs, truths = [], []
    try:
        images_all, labels_all = data
        for start in range(0, len(labels_all), bs):
            end = start + bs
            logits = model(prep(images_all[start:end].to(rt.device)))
            if class_id is None:
                if labels_all.ndim != 2 or logits.shape[1:] != (len(CLASS_NAMES), 2):
                    raise ValueError("Generalist membutuhkan label multilabel (N,10).")
                prob = torch.sigmoid(logits[:, :, 0])
                true = labels_all[start:end]
                if not torch.all((true == 0) | (true == 1)):
                    raise ValueError("Gunakan label asli (hard), BUKAN soft target teacher, untuk evaluasi.")
            else:
                if labels_all.ndim != 1 or logits.shape[1] != 2:
                    raise ValueError("Specialist membutuhkan label ID kelas dan 2 output.")
                prob = torch.sigmoid(logits[:, 0])
                true = labels_all[start:end] == int(class_id)
            probs.append(prob.detach().cpu().numpy())
            truths.append(true.detach().cpu().numpy())
    finally:
        model.train(was_training)
    if not probs:
        raise ValueError("Tidak dapat mengevaluasi dataset kosong.")
    probability = np.concatenate(probs)
    truth = np.concatenate(truths).astype(bool)
    if class_id is not None:
        metrics = _binary_metrics(truth, probability, threshold)
        metrics["class_name"] = CLASS_NAMES[class_id]
        return metrics

    predicted = probability >= threshold
    details = [
        dict(class_id=j, class_name=name, **_binary_metrics(truth[:, j], probability[:, j], threshold))
        for j, name in enumerate(CLASS_NAMES)
    ]
    tp = sum(d["tp"] for d in details)
    fp = sum(d["fp"] for d in details)
    fn = sum(d["fn"] for d in details)
    micro_precision = _safe_div(tp, tp + fp)
    micro_recall = _safe_div(tp, tp + fn)
    supports = np.array([d["support"] for d in details], dtype=float)

    def weighted(key):
        return float(np.average([d[key] for d in details], weights=supports)) if supports.sum() else 0.0

    def nanmean(key):
        return (
            float(np.nanmean([d[key] for d in details])) if any(np.isfinite(d[key]) for d in details) else float("nan")
        )

    return dict(
        n_samples=len(truth),
        accuracy=float(np.mean(predicted == truth)),  # Hamming/label accuracy
        exact_match_accuracy=float(np.mean(np.all(predicted == truth, axis=1))),
        hamming_loss=float(np.mean(predicted != truth)),
        precision=micro_precision,
        recall=micro_recall,
        f1=_safe_div(2 * tp, 2 * tp + fp + fn),
        precision_micro=micro_precision,
        recall_micro=micro_recall,
        f1_micro=_safe_div(2 * tp, 2 * tp + fp + fn),
        precision_macro=float(np.mean([d["precision"] for d in details])),
        recall_macro=float(np.mean([d["recall"] for d in details])),
        f1_macro=float(np.mean([d["f1"] for d in details])),
        precision_weighted=weighted("precision"),
        recall_weighted=weighted("recall"),
        f1_weighted=weighted("f1"),
        balanced_accuracy=float(np.mean([d["balanced_accuracy"] for d in details])),
        specificity=float(np.mean([d["specificity"] for d in details])),
        roc_auc=nanmean("roc_auc"),
        average_precision=nanmean("average_precision"),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=sum(d["tn"] for d in details),
        per_class=details,
    )


def evaluate_method_groups(rt, initial, groups, valid, test, class_id=None, unavailable_reasons=None):
    """Best checkpoint per method on VALIDATION, then metrics on valid and test."""
    unavailable_reasons = unavailable_reasons or {}
    model = deepcopy(initial)
    rows = []
    for method, points, stage in groups:
        base = dict(
            method=method,
            stage=stage,
            class_id=class_id if class_id is not None else -1,
            class_name=CLASS_NAMES[class_id] if class_id is not None else "Generalis",
            n_candidates=len(points),
        )
        if not points:
            rows.append(
                dict(**base, status="tidak tersedia", reason=unavailable_reasons.get(method, "Tidak ada kandidat"))
            )
            continue
        best = min(points, key=lambda p: p["score"])
        model.load_state_dict(best["state"])
        vm = classification_metrics(rt, model, valid, class_id=class_id)
        tm = classification_metrics(rt, model, test, class_id=class_id)
        eff = alpha_for_comparison(best)
        row = dict(
            **base,
            status="ok",
            reason="",
            checkpoint_name=best["name"],
            checkpoint_epoch=best.get("epoch", ""),
            valid_minimax_bce=best["score"],
            valid_objectives=best["objectives"].tolist(),
            alpha_raw=None if best["alpha"] is None else best["alpha"].tolist(),
            alpha_effective=None if eff is None else eff.tolist(),
        )
        for split, metrics in (("valid", vm), ("test", tm)):
            for key, value in metrics.items():
                row[f"{split}_{key}"] = value
        if class_id is None and rt.cfg.record_generalist_history:
            test_losses, _ = evaluate(rt, model, test, return_components=True)
            row.update(valid_mean_bce=float(np.mean(best["objectives"])), test_objectives=test_losses.tolist(),
                       test_mean_bce=float(test_losses.mean()), test_worst_bce=float(test_losses.max()))
        rows.append(row)
    del model
    return rows


def print_comparison(rows, title="PERBANDINGAN"):
    print("\n" + title)
    print(f"{'Metode':53} {'Status':15} {'Acc test':>10} {'Prec':>9} {'Recall':>9} {'F1':>9} {'AUC':>9}")
    for row in rows:
        if row["status"] != "ok":
            print(f"{row['method'][:53]:53} {row['status']:15} -- {row.get('reason', '')}")
            continue
        print(
            f"{row['method'][:53]:53} {'ok':15} {row['test_accuracy']:10.4f} {row['test_precision']:9.4f} "
            f"{row['test_recall']:9.4f} {row['test_f1']:9.4f} {row['test_roc_auc']:9.4f}"
        )
    if rows and rows[0]["class_id"] == -1:
        print("Generalist: Acc=Hamming accuracy, F1 di tabel=micro; F1 macro/weighted di CSV.")


def save_metrics_reports(rt, prefix, rows):
    """<prefix>_metrics.csv (scalars) + <prefix>_metrics.json (full detail incl. per class)."""
    scalar_rows = [{k: v for k, v in row.items() if not isinstance(v, (list, dict, tuple))} for row in rows]
    csv_path = rt.save_rows(f"{prefix}_metrics.csv", scalar_rows)
    json_path = rt.save_json(f"{prefix}_metrics.json", rows)
    print("Laporan:", csv_path, "dan", json_path)
