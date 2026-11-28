"""Trening. Każdy przebieg trafia do osobnego folderu runs/<data>_<nazwa>/.

  python -m src.train --config configs/loveda_crfsegnet.yaml
  python -m src.train --config configs/loveda_crfsegnet.yaml --seed 1     # nazwa przebiegu dostaje sufiks _s1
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
import yaml
from torch.utils.data import DataLoader

from src.datasets import CLASSES, build_datasets, normalize
from src.losses import SegLoss, estimate_class_weights
from src.metrics import evaluate, iou_per_class
from src.model.crfsegnet.models import build_model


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

    
    #leartrning rate, weight decay, muiltipler for backnbone lr 
    lr, wd, mult = t["lr"], t["weight_decay"], t.get("backbone_lr_mult")

    def split(params, lr_):
        if not t.get("no_wd_1d"):
            return [{"params": params, "lr": lr_, "weight_decay": wd}]
        return [{"params": [p for p in params if p.ndim >= 2], "lr": lr_, "weight_decay": wd},
                {"params": [p for p in params if p.ndim < 2], "lr": lr_, "weight_decay": 0.0}]

    if mult is None:
        groups = split(list(model.parameters()), lr)
    else:
        enc = model.backbone if hasattr(model, "backbone") else model.encoder   #different encoder names
        bb = list(enc.parameters()) 
        ids = {id(p) for p in bb} #unique ids for paraemeter of back bone
        rest = [p for p in model.parameters() if id(p) not in ids]
        groups = split(bb, lr * mult) + split(rest, lr)       
    return torch.optim.AdamW(groups)


def main():
    #configuration of training arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)# configs must be used 
    ap.add_argument("--seed", 
    type=int, help="nadpisz cfg.seed i dopisz _s<seed> do nazwy przebiegu") #seed is optional 
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg=yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"



    #run dir create
    run_dir = Path("runs") / f"{time.strftime('%Y%m%d_%H%M')}_{cfg['name']}"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    #seed assigned
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    t = cfg["train"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        print("Ready GPU has not been found, [y] if you want to continue using CPU:")
        cp=input().strip().lower()
        if cp != 'y':
            return 0
    
    #amp use? [describe]
    use_amp = t.get("amp", False) and device == "cuda"
    if device =="cuda":
        gpu= torch.cuda.get_device_name(0)
    else: 
        gpu=None
    
    #cudnn library
    torch.backends.cudnn.benchmark = bool(t.get("cudnn_benchmark", False)) and device == "cuda"
    print(f"device: {device}" + (f" ({gpu})" if gpu else "") + f" | run: {run_dir}")

    #dataset build
    train_ds, val_ds = build_datasets(cfg)
    aug = train_ds.dataset

    print("augumentation: (scale, jitter, rot90):", aug.scale, aug.jitter, aug.rot90)
    print(f"seed: {cfg['seed']} | train: {len(train_ds)} | val: {len(val_ds)}")

    #dataloader
    pin = device == "cuda"
    nw = t.get("num_workers", 0)
    train_dl = DataLoader(train_ds, t["batch_size"], shuffle=True, drop_last=True, num_workers=nw, pin_memory=pin)
    val_dl = DataLoader(val_ds, t.get("val_batch_size", t["batch_size"]),num_workers=min(nw, 2), pin_memory=pin)     # walidacja na dużych obrazach: mniejszy batch oszczędza VRAM
    
    #model build
    model = build_model(cfg["model"]).to(device)
    params_m = sum(p.numel() for p in model.parameters())/1e6
    print(f"parametry: {params_m:.3f} M")

    opt = build_optimizer(model, t)
    warm = int(t.get("warmup_iters", 0))
    total_it = t["epochs"] * len(train_dl)
    #scheduler 
    sched = torch.optim.lr_scheduler.LambdaLR(      # rozgrzewka liniowa + cosine, krokowane co iterację
        opt, lambda i: (i + 1) / warm if i < warm
        else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total_it - warm))))
    #if amp true:
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    #clipnig gradients:
    clip = t.get("grad_clip")
    #EMA:
    ema = EMA(model, t["ema_decay"]) if t.get("ema_decay") else None

    w = None
    if t.get("class_weights"):
        #in case we take other method than sqrt_inf
        mode = "sqrt_inv" if t["class_weights"] is True else t["class_weights"]
        w = estimate_class_weights(train_ds, mode)
        #saving class weights
        (run_dir / "class_weights.json").write_text(json.dumps(w.tolist()))
        print("wagi klas:", [round(x, 2) for x in w.tolist()])

    loss_fn = SegLoss(alpha=t.get("dice_weight", 3.0), w_aux=t.get("aux_weight", 0.4),
                      class_weights=w.to(device) if w is not None else None)

    log = run_dir / "metrics.csv"
    log.write_text("epoch,train_loss,val_ce,val_miou,lr,seconds\n")
    best, best_epoch, best_iou, elapsed = -1.0, 0, None, 0.0



    #main training loop


    for epoch in range(1, t["epochs"] + 1):
        t0 = time.time()
        model.train()
        total = 0.0

        #batch loop
        for img, mask in train_dl:
            img, mask = img.to(device, non_blocking=True), mask.to(device, non_blocking=True)

            #prediction 
            with torch.autocast(device_type=device, enabled=use_amp):
                res = model(normalize(img))

            out, aux = res if isinstance(res, tuple) else (res, None)   #CRFSegNet: (out, aux); modele z smp: tylko out
            loss = loss_fn(out.float(), mask, aux.float() if aux is not None else None)   

            
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            total += loss.item()
        t_train = time.time() - t0
        if device == "cuda":
            torch.cuda.empty_cache()               #clear cache 


        #validation
        t1 = time.time()
        eval_model = ema.module if ema else model      # walidacja i wybór najlepszego: na wagach EMA, jeśli włączone
        conf, vce = evaluate(eval_model, val_dl, device, use_amp)
        ious = iou_per_class(conf)
        score = ious.mean().item()
        t_val = time.time() - t1

        secs = time.time() - t0
        elapsed += secs
        if score > best:
            best, best_epoch, best_iou = score, epoch, ious
            torch.save({"model": eval_model.state_dict(), "cfg": cfg, "epoch": epoch, "miou": score},
                       run_dir / "best.pt")

        with open(log, "a") as f:
            f.write(f"{epoch},{total / len(train_dl):.5f},{vce:.5f},{score:.5f},{opt.param_groups[-1]['lr']:.3e},{secs:.1f}\n")
        print(f"epoch {epoch}/{t['epochs']} | loss {total / len(train_dl):.4f} | val CE {vce:.4f} | "
              f"val mIoU {score:.4f} | best {best:.4f} (ep {best_epoch}) | {secs:.0f}s (train {t_train:.0f}s, val {t_val:.0f}s)")

    summary = {
        "name": cfg["name"], "seed": cfg["seed"], "run_dir": str(run_dir), "device": device, "gpu": gpu,
        "torch": torch.__version__, "params_m": round(params_m, 4),
        "epochs_done": t["epochs"], "best_miou": round(best, 5), "best_epoch": best_epoch,
        "train_seconds": round(elapsed, 1), "ema_decay": t.get("ema_decay"),
        "best_epoch_iou": {n: round(best_iou[c].item(), 4) for c, n in enumerate(CLASSES)},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Gotowe. Najlepszy model: {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()