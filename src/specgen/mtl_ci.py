"""nov/99 path: binary ResNet specialists -> MTLNet generalist -> 95% CI + expand inference.

1. 10 one-vs-all specialists (2 outputs: bukan kelas / kelas), trained on ORIGINAL labels with
   class weights w_neg/w_pos; prior shift log(w_pos/w_neg) is corrected at inference.
2. Generalist with 10 heads (multi-label presence) trained ONLY on the specialists' soft targets.
3. Inference: MC-dropout + random shift samples; class present if the CI lower bound > 1/10.
4. Expand: double the samples for images whose predicted class COUNT changed; stop when stable.
"""

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .config import MTLCIConfig
from .data import (
    CLASS_NAMES,
    DS,
    K_MAX,
    N_CLASSES,
    crop_pad,
    load_fashion,
    make_multi_flexible,
    multihot,
    pad_fashion,
    prep,
)
from .mtl import FAMO, flat_grads, mgda_weights, pcgrad
from .pareto.explore import set_seed
from .tracking import start_run

THR = 1.0 / N_CLASSES  # ekspektasi per task = 0.1


def _grayscale_resnet(arch):
    bb = getattr(models, arch)(weights=None)
    bb.conv1 = nn.Conv2d(1, 64, 3, 1, 1, bias=False)
    bb.maxpool = nn.Identity()
    return bb


class BinarySpecialistNet(nn.Module):
    """2 logits: index 0 = BUKAN kelas dia, index 1 = kelas dia."""

    def __init__(self, arch="resnet18"):
        super().__init__()
        bb = _grayscale_resnet(arch)
        bb.fc = nn.Linear(bb.fc.in_features, 2)
        self.backbone = bb

    def forward(self, x):
        return self.backbone(x)


class MTLNet(nn.Module):
    """Shared backbone + dropout + one 'class present' logit per task -> (B, 10)."""

    def __init__(self, arch="resnet50", n_tasks=N_CLASSES, p_drop=0.2):
        super().__init__()
        bb = _grayscale_resnet(arch)
        feat = bb.fc.in_features
        bb.fc = nn.Identity()
        self.backbone = bb
        self.drop = nn.Dropout(p_drop)
        self.heads = nn.ModuleList([nn.Linear(feat, 1) for _ in range(n_tasks)])

    def forward(self, x):
        f = self.drop(self.backbone(x))
        return torch.cat([h(f) for h in self.heads], dim=1)


def mean_max_overlap(P):
    """Mean over images of the largest pairwise box overlap (fraction of a 28x28 garment)."""
    vals = []
    for p in P:
        b = p[p[:, 0] != -1]
        ov = [
            max(0, DS - abs(b[a, 0] - b[c, 0])) * max(0, DS - abs(b[a, 1] - b[c, 1])) / (DS * DS)
            for a in range(len(b))
            for c in range(a + 1, len(b))
        ]
        vals.append(max(ov) if ov else 0.0)
    return float(np.mean(vals))


def train_mtl(model, loss_fn, n_train, T, method, epochs, lr, bs, device):
    """AdamW + OneCycle; method 'ls' (mean loss) | 'pcgrad' | 'mgda' | 'famo'."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (n_train // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    shared = list(model.backbone.parameters())
    famo = FAMO(T, device) if method == "famo" else None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        tot, nb = 0.0, 0
        for s in range(0, n_train - bs + 1, bs):
            idx = perm[s : s + bs]
            losses = loss_fn(model, idx)
            opt.zero_grad()
            if method == "ls":
                (sum(losses) / T).backward()
            elif method == "famo":
                famo.weighted(torch.stack(losses)).backward()
            else:
                G = flat_grads(None, losses, shared)
                (sum(losses) / T).backward()  # grad untuk head
                g = pcgrad(G) / T if method == "pcgrad" else (mgda_weights(G) @ G)
                o = 0
                for p in shared:
                    n = p.numel()
                    p.grad = g[o : o + n].view_as(p).clone()
                    o += n
            opt.step()
            sched.step()
            if famo is not None:
                with torch.no_grad():
                    new = torch.stack(loss_fn(model, idx))
                famo.update(torch.stack(losses).detach(), new)
            tot += float(sum(losses).item()) / T
            nb += 1
        print(f"  epoch {ep + 1}/{epochs}  mean task loss = {tot / nb:.4f}")
    return model


def train_specialist(cfg: MTLCIConfig, c, Xs_t, Ys_t, device):
    set_seed(cfg.seed + c)
    model = BinarySpecialistNet(cfg.spec_arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    n = len(Xs_t)
    steps = cfg.spec_epochs * math.ceil(n / cfg.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps)
    w = torch.tensor([cfg.w_neg, cfg.w_pos], device=device)
    for _ in range(cfg.spec_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, cfg.bs):
            idx = perm[s : s + cfg.bs]
            x = prep(Xs_t[idx], shift=2)
            y = (Ys_t[idx] == c).long()  # label asli: 1 = kelas dia, 0 = bukan
            loss = F.cross_entropy(model(x), y, weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return model


@torch.no_grad()
def spec_prob(cfg: MTLCIConfig, model, X, bs=512):
    """P('kelas dia'), calibrated by removing the class-weight prior shift when prior_correct."""
    model.eval()
    out = []
    shift = math.log(cfg.w_pos / cfg.w_neg) if cfg.prior_correct else 0.0
    for s in range(0, len(X), bs):
        z = model(prep(X[s : s + bs]))
        out.append(torch.sigmoid(z[:, 1] - z[:, 0] - shift).cpu())
    return torch.cat(out).numpy()


def teacher_presence(cfg, specialists, X, P, device):
    """(N,10) soft target: max over filled slots of each specialist's probability."""
    out = np.zeros((len(X), N_CLASSES), np.float32)
    for k in range(K_MAX):
        valid = P[:, k, 0] != -1
        crops = torch.from_numpy(np.ascontiguousarray(crop_pad(X, P, k))).to(device)
        probs = np.stack([spec_prob(cfg, specialists[c], crops) for c in range(N_CLASSES)], axis=1)
        probs[~valid] = 0.0
        out = np.maximum(out, probs)
    return torch.from_numpy(out).to(device)


@torch.no_grad()
def sample_probs(model, Xb):
    model.eval()
    model.drop.train()  # MC-dropout aktif, BatchNorm tetap eval
    return torch.sigmoid(model(prep(Xb, shift=1))).cpu()


@torch.no_grad()
def ci_expand_predict(model, X, n0, max_rounds, z, thr=THR, bs=256):
    """CI-based presence with sample doubling for images whose class count still changes."""
    N = len(X)
    s1 = torch.zeros(N, N_CLASSES)
    s2 = torch.zeros(N, N_CLASSES)
    n = torch.zeros(N)

    def add(idx, m):
        for s in range(0, len(idx), bs):
            b = idx[s : s + bs]
            Xb = X[b.to(X.device)]
            for _ in range(m):
                p = sample_probs(model, Xb)
                s1[b] += p
                s2[b] += p * p
            n[b] += m

    def lower_bound(idx):
        nn_ = n[idx].unsqueeze(1)
        mean = s1[idx] / nn_
        var = ((s2[idx] - nn_ * mean**2) / (nn_ - 1)).clamp(min=0)
        return mean, mean - z * (var / nn_).sqrt()

    allidx = torch.arange(N)
    add(allidx, n0)
    mean, lo = lower_bound(allidx)
    present = lo > thr
    count = present.sum(1)
    rounds = torch.ones(N, dtype=torch.long)
    active = allidx.clone()
    hist = dict(
        present=[present.clone()],
        count=[count.clone()],
        lower=[lo.clone()],
        mean=[mean.clone()],
        n_total=[n0],
        n_active=[N],
    )
    for r in range(2, max_rounds + 2):
        if len(active) == 0:
            break
        n_active_now = len(active)
        add(active, int(n[active[0]].item()))  # gandakan jumlah sampel
        m_a, lo_a = lower_bound(active)
        pres_a = lo_a > thr
        cnt_a = pres_a.sum(1)
        # Dua himpunan kelas berbeda bisa berjumlah sama: gambar tetap berhenti.
        changed = cnt_a != count[active]
        mean[active], lo[active], present[active], count[active] = m_a, lo_a, pres_a, cnt_a
        rounds[active] = r
        hist["present"].append(present.clone())
        hist["count"].append(count.clone())
        hist["lower"].append(lo.clone())
        hist["mean"].append(mean.clone())
        hist["n_total"].append(int(n[active[0]].item()))
        hist["n_active"].append(n_active_now)
        active = active[changed]
    return dict(mean=mean, lower=lo, present=present, count=count, rounds=rounds, n=n, unstable=len(active), hist=hist)


def evaluate_sets(pred, truth):
    """exact_set (all classes right), count_acc (only the count), micro P/R/F1."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp = (pred & truth).sum()
    fp = (pred & ~truth).sum()
    fn = (~pred & truth).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return dict(
        exact_set=float((pred == truth).all(1).mean()),
        count_acc=float((pred.sum(1) == truth.sum(1)).mean()),
        precision=float(prec),
        recall=float(rec),
        f1=float(2 * prec * rec / max(prec + rec, 1e-9)),
    )


def run_mtl_ci(cfg: MTLCIConfig):
    """Full nov/99 experiment. Returns dict with specialists, generalist and inference results."""
    rt = start_run(cfg)
    cfg, device = rt.cfg, rt.device
    try:

        def as_dev(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(device)

        set_seed(cfg.seed)
        data = load_fashion(cfg.data_root, cfg.seed)
        Xg_tr, Yg_tr, Pg_tr = make_multi_flexible(data.tr_x, data.tr_y, cfg.n_train_multi, seed=1)
        Xg_val, Yg_val, Pg_val = make_multi_flexible(data.val_x, data.val_y, cfg.n_val_multi, seed=2)
        Xg_te, Yg_te, Pg_te = make_multi_flexible(data.te_x, data.te_y, cfg.n_test_multi, seed=3)
        Mh_te = multihot(Yg_te)

        n_h = (cfg.n_spec_hard + K_MAX - 1) // K_MAX
        Xh_raw, Yh_raw, Ph_raw = make_multi_flexible(data.tr_x, data.tr_y, n_h, seed=4)
        Xs_h, Ys_h = [], []
        for k in range(K_MAX):
            v = Ph_raw[:, k, 0] != -1
            Xs_h.append(crop_pad(Xh_raw, Ph_raw, k)[v])
            Ys_h.append(Yh_raw[v, k])
        Xs_h = np.concatenate(Xs_h)[: cfg.n_spec_hard]
        Ys_h = np.concatenate(Ys_h)[: cfg.n_spec_hard]
        single_x, single_y = data.tr_x[: cfg.n_single_train], data.tr_y[: cfg.n_single_train]
        Xs = np.concatenate([pad_fashion(single_x), Xs_h])
        Ys = np.concatenate([single_y, Ys_h])
        print("Data spesialis:", Xs.shape, "| Data tumpukan train:", Xg_tr.shape)
        print(f"Rata-rata overlap terbesar per gambar: {mean_max_overlap(Pg_tr[:2000]):.3f}")
        Xs_t, Ys_t = as_dev(Xs), as_dev(Ys)
        Xg_tr_t, Xg_te_t = as_dev(Xg_tr), as_dev(Xg_te)

        fig, ax = plt.subplots(1, 5, figsize=(12, 3))
        for i in range(5):
            ax[i].imshow(Xg_tr[i], cmap="gray")
            ax[i].axis("off")
            ax[i].set_title(", ".join(CLASS_NAMES[c] for c in np.where(multihot(Yg_tr[i : i + 1])[0])[0]), fontsize=7)
        plt.tight_layout()
        rt.save_figure(fig, "samples_train")

        # Stage 1: specialists
        specialists = []
        for c in range(N_CLASSES):
            t0 = time.time()
            specialists.append(train_specialist(cfg, c, Xs_t, Ys_t, device))
            print(f"Spesialis {c} ({CLASS_NAMES[c]}) selesai ({time.time() - t0:.0f}s)")
        te_x, te_y = data.te_x[: cfg.n_single_test], data.te_y[: cfg.n_single_test]
        Xte_single = as_dev(pad_fashion(te_x))
        spec_rows = []
        print(f"{'kelas':12s} acc    recall specificity")
        for c in range(N_CLASSES):
            p = spec_prob(cfg, specialists[c], Xte_single) > 0.5
            y = te_y == c
            row = dict(
                class_id=c,
                class_name=CLASS_NAMES[c],
                accuracy=float((p == y).mean()),
                recall=float(p[y].mean()),
                specificity=float((~p[~y]).mean()),
            )
            spec_rows.append(row)
            print(f"{CLASS_NAMES[c]:12s} {row['accuracy']:.4f} {row['recall']:.4f} {row['specificity']:.4f}")
        rt.save_rows("specialists_single_test.csv", spec_rows)

        # Stage 2: soft targets
        soft_t = teacher_presence(cfg, specialists, Xg_tr, Pg_tr, device)
        agree = float(((soft_t.cpu().numpy() > THR) == multihot(Yg_tr)).mean())
        print(f"Kesepakatan teacher vs ground truth (threshold {THR}): {agree:.4f}")

        # Stage 3: generalist from soft targets only
        def gen_loss_fn(model, idx):
            logits = model(prep(Xg_tr_t[idx], shift=1))
            tgt = soft_t[idx]
            return [F.binary_cross_entropy_with_logits(logits[:, c], tgt[:, c]) for c in range(N_CLASSES)]

        set_seed(cfg.seed)
        gen = MTLNet(cfg.gen_arch, p_drop=cfg.dropout).to(device)
        t0 = time.time()
        train_mtl(gen, gen_loss_fn, len(Xg_tr_t), N_CLASSES, cfg.method, cfg.gen_epochs, cfg.lr, cfg.bs, device)
        print(f"Generalis selesai ({time.time() - t0:.0f}s)")
        torch.save(
            {"architecture": f"MTLNet-{cfg.gen_arch}", "state_dict": gen.state_dict()},
            rt.path("checkpoints", "generalist.pt"),
        )

        # Inference: threshold 1/10 + CI 95% + expand
        t0 = time.time()
        res = ci_expand_predict(gen, Xg_te_t, cfg.n0, cfg.max_rounds, cfg.ci_z)
        print(
            f"Inferensi CI + expand selesai ({time.time() - t0:.0f}s). "
            f"Rata-rata ronde: {res['rounds'].float().mean():.2f}, belum stabil: {res['unstable']}"
        )
        base = evaluate_sets((res["mean"] > THR).numpy(), Mh_te)
        ci = evaluate_sets(res["present"].numpy(), Mh_te)
        print("Threshold 1/10 saja      :", {k: round(v, 4) for k, v in base.items()})
        print("CI 95% + expand (final)  :", {k: round(v, 4) for k, v in ci.items()})
        H = res["hist"]
        R = len(H["count"])
        round_rows = [
            dict(
                round=r + 1,
                n_samples=H["n_total"][r],
                n_active=H["n_active"][r],
                mean_count=float(H["count"][r].float().mean()),
                **evaluate_sets(H["present"][r].numpy(), Mh_te),
            )
            for r in range(R)
        ]
        rt.save_rows("ci_expand_rounds.csv", round_rows)
        rt.save_rows("ci_expand_summary.csv", [dict(method="threshold_1/10", **base), dict(method="ci95_expand", **ci)])
        rt.log({f"mtl_ci/{k}": v for k, v in ci.items()} | {"mtl_ci/teacher_agreement": agree})
        _plot_rounds(rt, round_rows)
        _plot_examples(rt, Xg_te, Mh_te, res)
        print(f"\nSelesai. Hasil: {rt.run_dir}")
        return dict(
            rt=rt,
            specialists=specialists,
            generalist=gen,
            result=res,
            truth=Mh_te,
            images=Xg_te,
            baseline_metrics=base,
            ci_metrics=ci,
            rounds=round_rows,
        )
    finally:
        rt.finish()


def _plot_rounds(rt, round_rows):
    rs = np.arange(1, len(round_rows) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for key, marker in (("count_acc", "o-"), ("exact_set", "s-"), ("f1", "^-")):
        ax[0].plot(rs, [r[key] for r in round_rows], marker, label=key)
    ax[0].set_xticks(rs)
    ax[0].set(xlabel="ronde expand (1 = sebelum expand)", title="Metrik per ronde")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    n_active = [r["n_active"] for r in round_rows]
    ax[1].bar(rs, n_active)
    ax[1].set_xticks(rs)
    ax[1].set(xlabel="ronde", ylabel="jumlah gambar", title="Gambar yang diproses tiap ronde")
    for r_, v in zip(rs, n_active):
        ax[1].text(r_, v, str(v), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    rt.save_figure(fig, "ci_expand_rounds")


def _plot_examples(rt, images, truth, res, n=8):
    n = min(n, len(images))
    fig, ax = plt.subplots(2, (n + 1) // 2, figsize=(16, 7), squeeze=False)
    for a, i in zip(ax.ravel(), range(n)):
        a.imshow(images[i], cmap="gray")
        a.axis("off")
        true = [CLASS_NAMES[c] for c in np.where(truth[i])[0]]
        pred = [CLASS_NAMES[c] for c in np.where(res["present"][i].numpy())[0]]
        a.set_title(
            f"Benar ({len(true)}): {', '.join(true)}\nPrediksi ({int(res['count'][i])}): {', '.join(pred)}\n"
            f"ronde={int(res['rounds'][i])}, n={int(res['n'][i])}",
            fontsize=8,
        )
    plt.tight_layout()
    rt.save_figure(fig, "ci_expand_examples")
