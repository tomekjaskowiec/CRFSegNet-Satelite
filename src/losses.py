import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn

from src.datasets import IGNORE, NUM_CLASSES


class SegLoss(nn.Module):
    """CE + alpha * Dice (+ w_aux * CE na głowicy pomocniczej, jeśli podana).
    Bez aux (U-Net, DeepLabV3+) to dokładnie ta sama strata, minus człon pomocniczy."""

    def __init__(self, alpha=3.0, w_aux=0.4, class_weights=None):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=IGNORE)
        self.dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE)
        self.alpha, self.w_aux = alpha, w_aux

    def forward(self, out, y, aux=None):
        loss = self.ce(out, y) + self.alpha * self.dice(out, y)
        if aux is not None:
            loss = loss + self.w_aux * self.ce(aux, y)
        return loss


def estimate_class_weights(ds, mode="sqrt_inv", n=300):
    idx = np.random.RandomState(0).choice(len(ds), min(n, len(ds)), replace=False)
    cnt = torch.zeros(NUM_CLASSES)
    for i in idx:
        _, m = ds[int(i)]
        cnt += torch.bincount(m[m != IGNORE].flatten(), minlength=NUM_CLASSES).float()
    freq = (cnt / cnt.sum().clamp(min=1)).clamp(min=1e-6)
    w = 1.0 / (freq.sqrt() if mode == "sqrt_inv" else freq)
    return w / w.mean()