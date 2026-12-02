"""Multi-Fashion-MNIST: overlapping garments on a 56x56 canvas, plus specialist crops.

Logic is unchanged from the reference notebook (archive/nov-original/84_*, cells 9-17, 48-49);
only the notebook globals became function arguments.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

# CANVAS dan DS: sisi kanvas dan pakaian (piksel). Kanvas diperluas, pakaian tetap 28x28 asli.
CANVAS, DS = 56, 28
# Maks. overlap kotak antar pakaian (fraksi luas 28x28) saat mencari posisi.
MAX_OVERLAP = 0.25
# Rentang jumlah pakaian per kanvas; K_MAX juga jumlah slot label/posisi.
K_MIN, K_MAX = 2, 4
CLASS_NAMES = ("T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot")
N_CLASSES = len(CLASS_NAMES)

Split = tuple[torch.Tensor, torch.Tensor]
"""(images uint8 [N,56,56], labels) kept on CPU; only the current batch moves to the device."""


@dataclass
class FashionSplits:
    """Fashion-MNIST split 54,000 train / 6,000 valid (by seed) / 10,000 test."""

    tr_x: np.ndarray
    tr_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    te_x: np.ndarray
    te_y: np.ndarray


def load_fashion(root: str, seed: int) -> FashionSplits:
    from torchvision import datasets

    train = datasets.FashionMNIST(root, train=True, download=True)
    test = datasets.FashionMNIST(root, train=False, download=True)
    all_x, all_y = train.data.numpy(), train.targets.numpy()
    # perm: urutan acak dari SEED; indeks yang sama menjaga pasangan gambar-label saat dibagi.
    perm = np.random.RandomState(seed).permutation(len(all_x))
    return FashionSplits(
        all_x[perm[:54000]],
        all_y[perm[:54000]],
        all_x[perm[54000:]],
        all_y[perm[54000:]],
        test.data.numpy(),
        test.targets.numpy(),
    )


def make_multi_flexible(imgs, labels, n, k_min=K_MIN, k_max=K_MAX, seed=1, max_overlap=MAX_OVERLAP, n_tries=30):
    """n kanvas berisi k_min..k_max pakaian yang boleh bertumpuk.

    Returns (X uint8 [n,56,56], Y class id per slot [n,k_max] (-1 = kosong),
    P top-left (row, col) per slot [n,k_max,2]).
    """
    rng = np.random.RandomState(seed)
    X = np.zeros((n, CANVAS, CANVAS), dtype=np.uint8)
    Y = np.full((n, k_max), -1, dtype=np.int64)
    P = np.full((n, k_max, 2), -1, dtype=np.int64)
    off = CANVAS - DS  # koordinat awal terbesar agar pakaian tetap muat
    for i in range(n):
        k_items = rng.randint(k_min, k_max + 1)
        idx = rng.randint(0, len(imgs), size=k_items)
        boxes = []
        for k, j in enumerate(idx):
            # Cari posisi dengan overlap terkecil; berhenti bila sudah <= max_overlap.
            best, best_ov = None, 9.0
            for _ in range(n_tries):
                py, px = rng.randint(0, off + 1), rng.randint(0, off + 1)
                ov = max(
                    [max(0, DS - abs(py - by)) * max(0, DS - abs(px - bx)) / (DS * DS) for by, bx in boxes], default=0.0
                )
                if ov < best_ov:
                    best, best_ov = (py, px), ov
                if ov <= max_overlap:
                    break
            py, px = best
            boxes.append((py, px))
            # Jumlahkan piksel dalam 16 bit lalu batasi ke 255.
            patch = X[i, py : py + DS, px : px + DS].astype(np.uint16) + imgs[j].astype(np.uint16)
            X[i, py : py + DS, px : px + DS] = np.minimum(patch, 255).astype(np.uint8)
            Y[i, k] = labels[j]
            P[i, k] = [py, px]
    return X, Y, P


def crop_pad(X, P, k):
    """Crop slot k of every canvas into the centre of a black canvas (empty slot -> black)."""
    out = np.zeros_like(X)
    o = (CANVAS - DS) // 2
    for i in range(len(X)):
        if P[i, k, 0] != -1:
            y, x = P[i, k]
            out[i, o : o + DS, o : o + DS] = X[i, y : y + DS, x : x + DS]
    return out


def pad_fashion(imgs):
    """Centre 28x28 images on a black 56x56 canvas."""
    out = np.zeros((len(imgs), CANVAS, CANVAS), np.uint8)
    o = (CANVAS - DS) // 2
    out[:, o : o + DS, o : o + DS] = imgs
    return out


def multihot(Y):
    """Slot labels (n, K_MAX) with -1 for empty -> presence matrix (n, 10) bool."""
    m = np.zeros((len(Y), N_CLASSES), dtype=bool)
    for k in range(Y.shape[1]):
        v = np.where(Y[:, k] != -1)[0]
        m[v, Y[v, k]] = True
    return m


def prep(xb, shift=0):
    """uint8 batch (B,56,56) -> float (B,1,56,56) in [0,1], optional random shift (pixels)."""
    x = xb.float().div(255).unsqueeze(1)
    if shift:
        sy, sx = random.randint(-shift, shift), random.randint(-shift, shift)
        x = F.pad(x, (shift,) * 4)
        x = x[:, :, shift + sy : shift + sy + CANVAS, shift + sx : shift + sx + CANVAS]
    return x


def specialist_splits(
    data: FashionSplits, n_spec_hard: int, n_single_train: int | None = None, n_eval: int | None = None
) -> tuple[Split, Split, Split]:
    """Specialist data: clean single images + crops from stacks, all with ORIGINAL labels.

    Valid selects models; test is only used after selection.
    """
    n_h = (n_spec_hard + K_MAX - 1) // K_MAX
    Xh_raw, Yh_raw, Ph_raw = make_multi_flexible(data.tr_x, data.tr_y, n_h, seed=4)
    Xs_h, Ys_h = [], []
    for k in range(K_MAX):
        v = Ph_raw[:, k, 0] != -1
        Xs_h.append(crop_pad(Xh_raw, Ph_raw, k)[v])
        Ys_h.append(Yh_raw[v, k])
    Xs_h = np.concatenate(Xs_h)[:n_spec_hard]
    Ys_h = np.concatenate(Ys_h)[:n_spec_hard]
    single_x, single_y = data.tr_x[:n_single_train], data.tr_y[:n_single_train]
    Xs = np.concatenate([pad_fashion(single_x), Xs_h])
    Ys = np.concatenate([single_y, Ys_h])
    train = torch.from_numpy(Xs), torch.from_numpy(Ys)
    valid = torch.from_numpy(pad_fashion(data.val_x[:n_eval])), torch.from_numpy(data.val_y[:n_eval])
    test = torch.from_numpy(pad_fashion(data.te_x[:n_eval])), torch.from_numpy(data.te_y[:n_eval])
    return train, valid, test


def generalist_split(images, labels, size, seed, targets_fn=None) -> Split:
    """(X uint8 [N,56,56], Y float [N,10]).

    Without `targets_fn` Y is the hard multi-hot label (valid/test). With it, Y comes from
    `targets_fn(canvas, positions)` -- the teachers' soft targets for training.
    """
    canvas, slots, positions = make_multi_flexible(images, labels, size, seed=seed)
    if targets_fn is None:
        target = torch.stack([torch.from_numpy((slots == c).any(axis=1)) for c in range(N_CLASSES)], dim=1).float()
    else:
        target = targets_fn(canvas, positions)
    return torch.from_numpy(canvas), target
