import torch
import torch.nn.functional as F

from src.datasets import CLASSES, IGNORE, NUM_CLASSES, normalize


@torch.no_grad()
def update_conf(conf, pred, target):
    valid = target != IGNORE
    idx = target[valid] * NUM_CLASSES + pred[valid]
    conf += torch.bincount(idx, minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)


def iou_per_class(conf):
    conf = conf.float()
    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    return tp / union.clamp(min=1)


def prf_per_class(conf):
    """conf[prawda, predykcja] -> (precision, recall, F1) na klasę. F1 = 2TP / (liczba predykcji + liczba pikseli prawdziwych)."""
    conf = conf.float()
    tp, pred, true = conf.diag(), conf.sum(0), conf.sum(1)
    return tp / pred.clamp(min=1), tp / true.clamp(min=1), 2 * tp / (pred + true).clamp(min=1)


def summarize(conf):
    """Macierz pomyłek -> słownik metryk (wartości w [0, 1])."""
    iou = iou_per_class(conf)
    p, r, f = prf_per_class(conf)
    return {"mIoU": iou.mean().item(), "mF1": f.mean().item(),
            "mPrecision": p.mean().item(), "mRecall": r.mean().item(),
            "pixel_acc": (conf.diag().sum() / conf.sum().clamp(min=1)).item(),
            "per_class": {n: {"IoU": iou[c].item(), "Precision": p[c].item(),
                              "Recall": r[c].item(), "F1": f[c].item()} for c, n in enumerate(CLASSES)}}


@torch.no_grad()
def evaluate(model, loader, device, amp=False):
    """Jedyna pętla ewaluacji (trening, predict, notebook). Zwraca (macierz pomyłek na CPU, val CE)."""
    model.eval()
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    ce, n = 0.0, 0
    for img, mask in loader:
        img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=amp):
            logits = model(normalize(img))
        ce += F.cross_entropy(logits.float(), mask, ignore_index=IGNORE).item(); n += 1
        update_conf(conf, logits.argmax(1), mask)
    return conf.cpu(), ce / max(n, 1)