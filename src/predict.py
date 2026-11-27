"""Predykcja i ewaluacja wytrenowanego modelu (CRFSegNet / U-Net / DeepLabV3+).

  python -m src.predict --ckpt runs/<folder>/best.pt --input zdjecia/        # maski + nakładki
  python -m src.predict --ckpt runs/<folder>/best.pt --eval val              # walidacja (holdout z train), pełne obrazy
  python -m src.predict --ckpt runs/<folder>/best.pt --eval test             # oficjalny LoveDA val jako test, pełne obrazy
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
from src.metrics import evaluate, summarize
from src.model.crfsegnet.models import build_model

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_model(ckpt_path, device):
    """Zwraca (model w trybie eval, cfg zapisany w checkpoincie)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["cfg"]
    model = build_model(dict(cfg["model"], pretrained=False)).to(device)
    model.load_state_dict(ckpt["model"])           # w checkpoincie już wagi EMA, jeśli trenowano z EMA
    return model.eval(), cfg


def colorize(mask):
    return COLORS[np.asarray(mask) % len(COLORS)]


@torch.no_grad()
def predict(model, img):
    """img: (B,3,H,W) w [0,1] na urządzeniu modelu -> (B,H,W) indeksy klas 0..6."""
    return model(normalize(img)).argmax(1)


def run_files(model, a, device):
    src = Path(a.input)
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"Brak obrazów w {src}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for f in files:
        img = Image.open(f).convert("RGB")
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        pred = predict(model, x)[0].cpu().numpy().astype(np.uint8)
        Image.fromarray(pred).save(out / f"{f.stem}_mask.png")                      # indeksy klas
        ov = (np.asarray(img) * (1 - a.alpha) + colorize(pred) * a.alpha).astype(np.uint8)
        Image.fromarray(ov).save(out / f"{f.stem}_overlay.png")                    # podgląd kolorowy
        print(f"{f.name} -> {out}")


def eval_split(ckpt, split, device, out=None, batch_size=1):
    """Metryki na pełnych obrazach (`val` = holdout z train, `test` = oficjalny LoveDA val).
    Zapisuje <out>/<split>.json i <out>/<split>_confusion.csv (domyślnie <run>/eval), zwraca słownik."""
    model, cfg = load_model(ckpt, device)
    cfg = copy.deepcopy(cfg)
    cfg["data"]["val_crop"] = None
    ds = build_test(cfg) if split == "test" else build_datasets(cfg)[1]
    dl = DataLoader(ds, batch_size, num_workers=cfg["train"].get("num_workers", 0))
    conf, _ = evaluate(model, dl, device)
    res = {"split": split, "n": len(ds), "ckpt": str(ckpt), "seed": cfg["seed"], **summarize(conf)}
    out = Path(out) if out else Path(ckpt).parent / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savetxt(out / f"{split}_confusion.csv", conf.numpy(), fmt="%d", delimiter=",")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--input", help="obraz lub folder z obrazami")
    ap.add_argument("--eval", choices=["val", "test"], help="policz metryki: val = holdout z train, test = oficjalny LoveDA val")
    ap.add_argument("--out", help="folder wyjściowy (domyślnie <run>/predictions lub <run>/eval)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=1)
    a = ap.parse_args()
    if not a.input and not a.eval:
        ap.error("podaj --input albo --eval")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.eval:
        res = eval_split(a.ckpt, a.eval, device, a.out, a.batch_size)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        a.out = a.out or str(Path(a.ckpt).parent / "predictions")
        run_files(load_model(a.ckpt, device)[0], a, device)


if __name__ == "__main__":
    main()