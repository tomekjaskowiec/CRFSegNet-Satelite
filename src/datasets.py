import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset

# LoveDA po remapie: surowe etykiety 1..7 -> 0..6, surowe 0 (no-data) -> IGNORE
CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
NUM_CLASSES = len(CLASSES)
IGNORE = 255

COLORS = np.array([
    [255, 255, 255], [255, 0, 0], [255, 255, 0], [0, 0, 255],
    [159, 129, 183], [0, 255, 0], [255, 195, 128],
], dtype=np.uint8)

MEAN = (0.485, 0.456, 0.406)   
STD = (0.229, 0.224, 0.225)


def normalize(x):
    return (x - x.new_tensor(MEAN).view(3, 1, 1)) / x.new_tensor(STD).view(3, 1, 1)


def color_jitter(img, j):
    b, c, s = (random.uniform(1 - j, 1 + j) for _ in range(3))
    img = img * b
    m = img.mean()
    img = (img - m) * c + m
    g = img.mean(0, keepdim=True)
    img = (img - g) * s + g
    return img.clamp(0, 1)


class LoveDASeg(Dataset):
    def __init__(self, root, split, train, crop, scale=(1.0, 1.0), jitter=0.0, rot90=False):
        from torchgeo.datasets import LoveDA

        self.ds = LoveDA(root=root, split=split, download=False)
        self.train, self.crop = train, crop
        self.scale, self.jitter, self.rot90 = scale, jitter, rot90

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        s = self.ds[index]
        img = s["image"].float() / 255.0
        mask = s["mask"].long()
        if mask.ndim == 3:
            mask = mask.squeeze(0)
        mask = mask - 1                          # remap: 1..7 -> 0..6
        mask[mask < 0] = IGNORE                  # surowe 0 (no-data) -> ignorowane
        if self.crop is None:                    # pełny obraz (ewaluacja / predykcja)
            return img, mask
        c = self.crop
        if not self.train:                       # walidacja: stały wycinek z lewego górnego rogu
            return img[:, :c, :c], mask[:c, :c]
        _, h, w = img.shape
        lo, hi = self.scale
        sc = math.exp(random.uniform(math.log(lo), math.log(hi)))     # skala log-jednostajna: zoom in/out równie prawdopodobne
        cs = min(int(round(c / sc)), h, w)                            # wycinek c/scale px -> skalowany do c
        y, x = random.randint(0, h - cs), random.randint(0, w - cs)
        img, mask = img[:, y:y + cs, x:x + cs], mask[y:y + cs, x:x + cs]
        if cs != c:
            img = F.interpolate(img[None], size=(c, c), mode="bilinear", align_corners=False,
                                antialias=cs > c)[0]                     # antialias przy zmniejszaniu
            mask = F.interpolate(mask[None, None].float(), size=(c, c), mode="nearest")[0, 0].long()
        if random.random() < 0.5:
            img, mask = img.flip(-1), mask.flip(-1)
        if random.random() < 0.5:
            img, mask = img.flip(-2), mask.flip(-2)
        if self.rot90:
            k = random.randint(0, 3)
            img, mask = torch.rot90(img, k, (1, 2)), torch.rot90(mask, k, (0, 1))
        if self.jitter > 0:
            img = color_jitter(img, self.jitter)
        return img, mask


def holdout_split(n, frac, seed):
    """Stały podział indeksów (niezależny od seedu treningu - wszystkie seedy widzą ten sam podział)."""
    perm = np.random.RandomState(seed).permutation(n)
    k = int(round(n * frac))
    return sorted(perm[k:].tolist()), sorted(perm[:k].tolist())


def build_datasets(cfg):
    """Trening i walidacja z oficjalnego `train` (podział po obrazach, stały seed).
    Oficjalny `val` zostaje wyłącznie jako zbiór testowy -> build_test().
    data.val_crop: null = walidacja na pełnych obrazach."""
    d = cfg["data"]
    crop = d.get("crop", 256)
    aug = dict(scale=tuple(d.get("scale", (1.0, 1.0))),
               jitter=d.get("color_jitter", 0.0), rot90=d.get("rot90", False))
    tr = LoveDASeg(d["root"], "train", True, crop, **aug)
    va = LoveDASeg(d["root"], "train", False, d.get("val_crop", crop))
    tr_idx, va_idx = holdout_split(len(tr), d.get("holdout_frac", 0.15), d.get("split_seed", 0))
    return Subset(tr, tr_idx), Subset(va, va_idx)


def build_test(cfg):
    """Zbiór testowy = oficjalny LoveDA `val` (split `test` nie ma publicznych masek), pełne obrazy."""
    return LoveDASeg(cfg["data"]["root"], "val", False, None)