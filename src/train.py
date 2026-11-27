"""Trening. Każdy przebieg trafia do osobnego folderu runs/<data>_<nazwa>/.

  python -m src.train --config configs/loveda_crfsegnet_v3_check.yaml
  python -m src.train --config configs/loveda_crfsegnet_v3.yaml
  python -m src.train --resume runs/<folder>/last.pt      # wznowienie
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.datasets import build_datasets, normalize
from src.model.crfsegnet.crfsegnet import CRFSegLoss
from src.model.crfsegnet.models import build_model


# ---------------------------------------------------------------- metryki
@torch.no_grad()
def update_conf(conf, pred, target, nc, ignore):
    valid = target != ignore
    idx = target[valid] * nc + pred[valid]
    conf += torch.bincount(idx, minlength=nc * nc).view(nc, nc)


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


def estimate_class_weights(ds, nc, ign, mode="sqrt_inv", n=300):
    idx = np.random.RandomState(0).choice(len(ds), min(n, len(ds)), replace=False)
    cnt = torch.zeros(nc)
    for i in idx:
        _, m = ds[int(i)]
        cnt += torch.bincount(m[m != ign].flatten(), minlength=nc).float()[:nc]
    freq = (cnt / cnt.sum().clamp(min=1)).clamp(min=1e-6)
    w = 1.0 / (freq.sqrt() if mode == "sqrt_inv" else freq)
    keep = [c for c in range(nc) if c != ign]
    w = w / w[keep].mean()
    if 0 <= ign < nc:
        w[ign] = 0.0
    return w


# ---------------------------------------------------------------- EMA wag
class EMA:
    """Wykładnicza średnia krocząca wag i buforów (BN). Rozgrzewka: decay rośnie od ~0.1 do `decay`."""

    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(m.detach(), alpha=1 - d)
            else:
                e.copy_(m)



def build_optimizer(model, t):
    """lr dekodera = t.lr; backbone = lr * backbone_lr_mult (jeśli podano).
    no_wd_1d: true -> bez weight decay dla biasów, norm i layer_scale (parametry 1-wymiarowe)."""
    lr, wd, mult = t["lr"], t["weight_decay"], t.get("backbone_lr_mult")

    def split(params, lr_):
        if not t.get("no_wd_1d"):
            return [{"params": params, "lr": lr_, "weight_decay": wd}]
        return [{"params": [p for p in params if p.ndim >= 2], "lr": lr_, "weight_decay": wd},
                {"params": [p for p in params if p.ndim < 2], "lr": lr_, "weight_decay": 0.0}]

    if mult is None:
        groups = split(list(model.parameters()), lr)
    else:
        enc = model.backbone if hasattr(model, "backbone") else model.encoder   # CRFSegNet: backbone, smp: encoder
        bb = list(enc.parameters()); ids = {id(p) for p in bb}
        rest = [p for p in model.parameters() if id(p) not in ids]
        groups = split(bb, lr * mult) + split(rest, lr)       # ostatnia grupa = lr dekodera (do logowania)
    return torch.optim.AdamW(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--resume")
    ap.add_argument("--seed", type=int, help="nadpisz cfg.seed i dopisz _s<seed> do nazwy przebiegu (ignorowane przy --resume)")
    ap.add_argument("--workers", type=int, help="nadpisz train.num_workers (przy --resume config z yaml jest ignorowany)")
    args = ap.parse_args()
    if not args.config and not args.resume:
        ap.error("podaj --config albo --resume")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        cfg = ckpt["cfg"]
        run_dir = Path(args.resume).parent
    else:
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
        if args.seed is not None:
            cfg["seed"] = args.seed
            cfg["name"] = f"{cfg['name']}_s{args.seed}"
        run_dir = Path("runs") / f"{time.strftime('%Y%m%d_%H%M')}_{cfg['name']}"
        run_dir.mkdir(parents=True, exist_ok=True)
        with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    if args.workers is not None:
        cfg["train"]["num_workers"] = args.workers

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    t, nc, ign = cfg["train"], cfg["model"]["classes"], cfg["train"]["ignore_index"]
    use_amp = t.get("amp", False) and device == "cuda"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    torch.backends.cudnn.benchmark = bool(t.get("cudnn_benchmark", False)) and device == "cuda"
    print(f"device: {device}" + (f" ({gpu})" if gpu else ""))
    print(f"run: {run_dir}")

    train_ds, val_ds = build_datasets(cfg)
    base = getattr(train_ds, "dataset", train_ds)        # Subset (holdout) -> właściwy dataset
    print("augmentacja (scale, jitter, rot90):", getattr(base, "scale", None),
          getattr(base, "jitter", None), getattr(base, "rot90", None))
    print(f"seed: {cfg['seed']} | train: {len(train_ds)} | val: {len(val_ds)} | holdout: {cfg['data'].get('holdout', False)}")
    pin = device == "cuda"
    train_dl = DataLoader(train_ds, t["batch_size"], shuffle=True, drop_last=True,
                          num_workers=t["num_workers"], pin_memory=pin)
    val_dl = DataLoader(val_ds, t.get("val_batch_size", t["batch_size"]),     # walidacja na dużych obrazach: mniejszy batch oszczędza VRAM
                        num_workers=min(t["num_workers"], 2), pin_memory=pin)

    mcfg = dict(cfg["model"])
    if ckpt:
        mcfg["pretrained"] = False      # wagi i tak zaraz wczytamy z checkpointu
    model = build_model(mcfg).to(device)
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"parametry: {params_m:.3f} M")

    opt = build_optimizer(model, t)
    warm = int(t.get("warmup_iters", 0))
    per_iter = warm > 0
    if per_iter:        # rozgrzewka liniowa + cosine, krokowane CO ITERACJĘ
        total_it = t["epochs"] * len(train_dl)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: (i + 1) / warm if i < warm
            else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total_it - warm))))
    else:               # bez rozgrzewki: cosine krokowany co epokę
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])
    mult = t.get("backbone_lr_mult")
    print(f"lr: reszta={t['lr']:.2e}, backbone={t['lr'] * (mult if mult is not None else 1):.2e}, "
          f"warmup_iters={warm}, iter/epoka={len(train_dl)}, per_iter={per_iter}, "
          f"grad_clip={t.get('grad_clip')}, ema={t.get('ema_decay')}")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = CRFSegLoss(ignore_index=ign, alpha=t.get("dice_weight", 3.0), w_aux=t.get("aux_weight", 0.4))
    if t.get("class_weights"):
        mode = "sqrt_inv" if t["class_weights"] is True else t["class_weights"]
        cw_file = run_dir / "class_weights.json"
        if cw_file.exists():
            w = torch.tensor(json.loads(cw_file.read_text()))
        else:
            w = estimate_class_weights(train_ds, nc, ign, mode)
            cw_file.write_text(json.dumps(w.tolist()))
        print("wagi klas:", [round(x, 2) for x in w.tolist()])
        loss_fn.ce = nn.CrossEntropyLoss(weight=w.to(device), ignore_index=ign)

    start, best, best_epoch, elapsed = 0, -1.0, 0, 0.0
    if ckpt:
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start, best = ckpt["epoch"], ckpt["best"]
        best_epoch, elapsed = ckpt.get("best_epoch", 0), ckpt.get("elapsed", 0.0)

    ema = EMA(model, t["ema_decay"]) if t.get("ema_decay") else None
    if ema and ckpt and "ema" in ckpt:
        ema.module.load_state_dict(ckpt["ema"]); ema.n = ckpt.get("ema_n", 0)
    clip = t.get("grad_clip")

    log = run_dir / "metrics.csv"
    if not log.exists():
        log.write_text("epoch,train_loss,val_ce,val_miou,lr,seconds\n")
    with_vce = "val_ce" in log.read_text().splitlines()[0]    # stare logi (bez val_ce) dalej działają

    names = cfg.get("classes", [str(i) for i in range(nc)])
    keep = [c for c in range(nc) if c != ign]
    ious = None

    for epoch in range(start + 1, t["epochs"] + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for img, mask in train_dl:
            img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            with torch.autocast(device_type=device, enabled=use_amp):
                res = model(normalize(img))
            out, aux = res if isinstance(res, tuple) else (res, None)   # CRFSegNet: (out, aux); modele z smp: tylko out
            if aux is not None:
                loss = loss_fn(out.float(), aux.float(), mask)         # loss w fp32 (Dice wrażliwy na fp16)
            else:
                loss = loss_fn.ce(out.float(), mask) + loss_fn.alpha * loss_fn.dice(out.float(), mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            if per_iter:
                sched.step()                # harmonogram z rozgrzewką: co iterację
            if ema:
                ema.update(model)
            total += loss.item()
        if not per_iter:
            sched.step()
        t_train = time.time() - t0
        if device == "cuda":
            torch.cuda.empty_cache()               # zwolnij cache po treningu przed walidacją

        t1 = time.time()
        eval_model = ema.module if ema else model      # walidacja i wybór najlepszego: na wagach EMA, jeśli włączone
        eval_model.eval()
        conf = torch.zeros(nc, nc, dtype=torch.long, device=device)
        vce, nb = 0.0, 0
        with torch.no_grad():
            for img, mask in val_dl:
                img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                with torch.autocast(device_type=device, enabled=use_amp):
                    logits = eval_model(normalize(img))
                vce += F.cross_entropy(logits.float(), mask, ignore_index=ign).item(); nb += 1
                update_conf(conf, logits.argmax(1), mask, nc, ign)
        vce /= max(nb, 1)
        ious = iou_per_class(conf).cpu()
        score = ious[keep].mean().item()
        t_val = time.time() - t1

        secs = time.time() - t0
        elapsed += secs
        if score > best:
            best, best_epoch = score, epoch
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "epoch": epoch, "best": best, "best_epoch": best_epoch, "elapsed": elapsed, "cfg": cfg}
        if ema:
            state["ema"], state["ema_n"] = ema.module.state_dict(), ema.n
        torch.save(state, run_dir / "last.pt")
        if best_epoch == epoch:
            torch.save(state, run_dir / "best.pt")

        vce_col = f"{vce:.5f}," if with_vce else ""
        with open(log, "a") as f:
            f.write(f"{epoch},{total / len(train_dl):.5f},{vce_col}{score:.5f},{opt.param_groups[-1]['lr']:.3e},{secs:.1f}\n")
        print(f"epoch {epoch}/{t['epochs']} | loss {total / len(train_dl):.4f} | val CE {vce:.4f} | "
              f"val mIoU {score:.4f} | best {best:.4f} (ep {best_epoch}) | {secs:.0f}s (train {t_train:.0f}s, val {t_val:.0f}s)")

    summary = {
        "name": cfg["name"], "seed": cfg["seed"], "data": cfg["data"], "run_dir": str(run_dir), "device": device, "gpu": gpu,
        "torch": torch.__version__, "params_m": round(params_m, 4),
        "epochs_done": t["epochs"], "best_miou": round(best, 5), "best_epoch": best_epoch,
        "train_seconds": round(elapsed, 1), "ema_decay": t.get("ema_decay"),
        "last_epoch_iou": ({names[c]: round(ious[c].item(), 4) for c in keep} if ious is not None else None),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Gotowe. Najlepszy model: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()