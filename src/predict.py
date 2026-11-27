"""Predykcja i ewaluacja wytrenowanego CRFSegNet.

  python -m src.predict --ckpt runs/<folder>/best.pt --input zdjecia/            # maski + nakładki
  python -m src.predict --ckpt runs/<folder>/best.pt --input obraz.png --flip   # TTA (odbicie poziome)
  python -m src.predict --ckpt runs/<folder>/best.pt --eval                      # mIoU na zbiorze val z configu
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.datasets import COLORS, build_datasets, build_test, normalize
from src.model.crfsegnet.models import build_model
from src.train import iou_per_class, prf_per_class, update_conf

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_model(ckpt_path, device):
    """Zwraca (model w trybie eval, cfg zapisany w checkpoincie)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["cfg"]
    mcfg = dict(cfg["model"], pretrained=False)
    model = build_model(mcfg).to(device)
    model.load_state_dict(ckpt.get("ema", ckpt["model"]))      # jeśli trenowano z EMA, używamy uśrednionych wag
    return model.eval(), cfg


def colorize(mask):
    return COLORS[np.asarray(mask) % len(COLORS)]


@torch.no_grad()
def predict(model, img, flip=False):
    """img: (B,3,H,W) w [0,1] na urządzeniu modelu -> (B,H,W) indeksy klas."""
    x = normalize(img)
    p = model(x).softmax(1)
    if flip:
        p = (p + model(x.flip(-1)).softmax(1).flip(-1)) / 2
    return p.argmax(1)


def run_files(model, cfg, a, device):
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"Brak obrazów w {src}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = Image.open(f).convert("RGB")
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        pred = predict(model, x, a.flip)[0].cpu().numpy().astype(np.uint8)
        Image.fromarray(pred).save(out / f"{f.stem}_mask.png")                      # indeksy klas
        ov = (np.asarray(img) * (1 - a.alpha) + colorize(pred) * a.alpha).astype(np.uint8)
        Image.fromarray(ov).save(out / f"{f.stem}_overlay.png")                    # podgląd kolorowy
        print(f"{f.name} -> {out}")


def run_eval(model, cfg, a, device):
    cfg = copy.deepcopy(cfg)
    cfg["data"]["val_crop"] = None                      # ewaluacja na pełnych obrazach
    val_ds = build_test(cfg) if a.test else build_datasets(cfg)[1]
    dl = DataLoader(val_ds, a.batch_size, num_workers=cfg["train"].get("num_workers", 0))
    nc, ign = cfg["model"]["classes"], cfg["train"]["ignore_index"]
    names = cfg.get("classes", [str(i) for i in range(nc)])
    keep = [c for c in range(nc) if c != ign]
    conf = torch.zeros(nc, nc, dtype=torch.long, device=device)
    for img, mask in dl:
        img, mask = img.to(device), mask.to(device)
        update_conf(conf, predict(model, img, a.flip), mask, nc, ign)
    iou = iou_per_class(conf).cpu()
    acc = (conf.diag().sum() / conf.sum().clamp(min=1)).item()
    prec, rec, f1 = (x.cpu() for x in prf_per_class(conf))
    per = lambda v: {names[c]: round(v[c].item(), 4) for c in keep}
    res = {"split": "test (oficjalny val)" if a.test else "val z configu",
           "mIoU": round(iou[keep].mean().item(), 5), "mF1": round(f1[keep].mean().item(), 5),
           "mPrecision": round(prec[keep].mean().item(), 5), "mRecall": round(rec[keep].mean().item(), 5),
           "pixel_acc": round(acc, 5),
           "IoU": per(iou), "Precision": per(prec), "Recall": per(rec), "F1": per(f1)}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savetxt(out / "confusion_matrix.csv", conf.cpu().numpy(), fmt="%d", delimiter=",")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"zapisano w {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", help="obraz lub folder z obrazami")
    ap.add_argument("--eval", action="store_true", help="policz mIoU na zbiorze val z configu")
    ap.add_argument("--test", action="store_true", help="z --eval: oficjalny LoveDA val jako zbiór testowy (wymaga data.holdout)")
    ap.add_argument("--out", help="folder wyjściowy (domyślnie <run>/predictions lub <run>/eval)")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=1)
    a = ap.parse_args()
    if not a.input and not a.eval:
        ap.error("podaj --input albo --eval")
    run_dir = Path(a.ckpt).parent
    a.out = a.out or str(run_dir / ("eval" if a.eval else "predictions"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(a.ckpt, device)
    (run_eval if a.eval else run_files)(model, cfg, a, device)


if __name__ == "__main__":
    main()