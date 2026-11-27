import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
import torch.nn.functional as F


#loveda kolory
COLORS = np.array([
    [0, 0, 0], [255, 255, 255], [255, 0, 0], [255, 255, 0],
    [0, 0, 255], [159, 129, 183], [0, 255, 0], [255, 195, 128],
], dtype=np.uint8) 


MEAN = (0.485, 0.456, 0.406)   # statystyki ImageNet - na nich pretrenowany jest PoolFormer
STD = (0.229, 0.224, 0.225)


def normalize(x):
    if x.shape[-3] != 3:
        return (x - 0.5) / 0.5
    return (x - x.new_tensor(MEAN).view(3, 1, 1)) / x.new_tensor(STD).view(3, 1, 1)

class SyntheticSeg(Dataset):
    """Losowe dane - tylko do sprawdzenia, że pipeline działa."""

    def __init__(self, n, crop, channels, classes):
        self.n, self.crop, self.channels, self.classes = n, crop, channels, classes

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        img = torch.rand(self.channels, self.crop, self.crop)
        mask = torch.randint(1, self.classes, (self.crop, self.crop))
        return img, mask



def color_jitter(img, j):
    b, c, s = (random.uniform(1 - j, 1 + j) for _ in range(3))
    img = img * b
    m = img.mean()
    img = (img - m) * c + m
    g = img.mean(0, keepdim=True)
    img = (img - g) * s + g
    return img.clamp(0, 1)


class LoveDAWrapper(Dataset):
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


def build_test(cfg):
    """Zbiór testowy = oficjalny LoveDA `val` (split `test` nie ma publicznych masek), pełne obrazy.
    Wolno go użyć tylko, gdy trening szedł z data.holdout: true (walidacja wydzielona z `train`)."""
    d = cfg["data"]
    if d["name"] != "loveda":
        raise ValueError("build_test: tylko loveda")
    return LoveDAWrapper(d["root"], "val", False, None)


def build_datasets(cfg):
    d, m = cfg["data"], cfg["model"]
    crop = d.get("crop", 256)
    if d["name"] == "synthetic":
        return (SyntheticSeg(64, crop, m["in_channels"], m["classes"]),
                SyntheticSeg(16, crop, m["in_channels"], m["classes"]))
    if d["name"] == "loveda":
        # augmentacja treningowa z configu (domyślnie wyłączona); data.val_crop: null = walidacja na pełnych obrazach
        aug = dict(scale=tuple(d.get("scale", (1.0, 1.0))),
                   jitter=d.get("color_jitter", 0.0), rot90=d.get("rot90", False))
        if d.get("holdout"):
            # trening i walidacja z oficjalnego `train` (podział po obrazach, stały seed);
            # oficjalny `val` zostaje wyłącznie jako test -> build_test()
            tr = LoveDAWrapper(d["root"], "train", True, crop, **aug)
            va = LoveDAWrapper(d["root"], "train", False, d.get("val_crop", crop))
            tr_idx, va_idx = holdout_split(len(tr), d.get("holdout_frac", 0.15), d.get("split_seed", 0))
            return Subset(tr, tr_idx), Subset(va, va_idx)
        return (LoveDAWrapper(d["root"], "train", True, crop, **aug),
                LoveDAWrapper(d["root"], "val", False, d.get("val_crop", crop)))
    raise ValueError(f"Nieznany dataset: {d['name']}")