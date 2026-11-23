"""Wizualizacja: obraz | maska prawdziwa | predykcja (zbiór val z configu zapisanego w checkpoincie).

  python -m src.visualize --ckpt runs/<folder>/best.pt --n 8
"""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.datasets import build_datasets
from src.predict import colorize, load_model, predict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", help="domyślnie <run>/preds")
    p.add_argument("--full", action="store_true", help="pełne obrazy zamiast cropów z configu")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(a.ckpt, device)
    cfg = copy.deepcopy(cfg)
    if a.full:
        cfg["data"]["val_crop"] = None
    _, ds = build_datasets(cfg)

    out = Path(a.out) if a.out else Path(a.ckpt).parent / "preds"
    out.mkdir(parents=True, exist_ok=True)
    idxs = np.linspace(0, len(ds) - 1, min(a.n, len(ds)), dtype=int)   # próbki równomiernie po zbiorze

    for k, i in enumerate(idxs):
        img, mask = ds[int(i)]
        pred = predict(model, img[None].to(device))[0].cpu().numpy()
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(img.permute(1, 2, 0).numpy()); ax[0].set_title("obraz")
        ax[1].imshow(colorize(mask.numpy())); ax[1].set_title("maska prawdziwa")
        ax[2].imshow(colorize(pred)); ax[2].set_title("predykcja")
        for x in ax:
            x.axis("off")
        plt.tight_layout()
        plt.savefig(out / f"pred_{k:02d}.png", dpi=100)
        plt.close(fig)
    print(f"Zapisano {len(idxs)} obrazków w {out}")


if __name__ == "__main__":
    main()