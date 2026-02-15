#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午2:52
# @Project  : Maize_CV
# @File     : baseline1_selectivenet_train.py
# baseline1_selectivenet_train.py
from __future__ import annotations
import argparse, os, json, time
import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms
from sklearn.metrics import f1_score

from baseline1_selectivenet_model import SelectiveNet, SelectiveNetCfg, selective_loss
from rims_utils import (
    pick_split_col, normalize_split_value, map_du_to_risk,
    compute_phy_stats, save_json, MaizeRiskDataset
)


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_val_f1(model: SelectiveNet, loader: DataLoader, device: str):
    model.eval()
    ys, yh = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        out = model(x, return_parts=True)
        pred = out["logits"].argmax(dim=1)
        ys.append(y.detach().cpu().numpy())
        yh.append(pred.detach().cpu().numpy())
    ys = np.concatenate(ys)
    yh = np.concatenate(yh)
    macro = float(f1_score(ys, yh, average="macro"))
    micro = float(f1_score(ys, yh, average="micro"))
    return macro, micro


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True)
    ap.add_argument("--image_root", default="")
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--split_col", default="auto")
    ap.add_argument("--img_size", type=int, default=224)

    ap.add_argument("--backbone", default="swin_tiny_patch4_window7_224")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label_smoothing", type=float, default=0.0)

    # SelectiveNet knobs (paper principle)
    ap.add_argument("--target_coverage", type=float, default=0.20)
    ap.add_argument("--lambda_cov", type=float, default=32.0)
    ap.add_argument("--alpha_aux", type=float, default=0.5)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--pretrained", type=int, default=1)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)
    set_seed(args.seed)

    df = pd.read_csv(args.csv_path)
    split_col = pick_split_col(df, args.split_col)
    df["_split"] = df[split_col].apply(normalize_split_value)

    # Required columns (same as RiMS pipeline)
    for c in ["image_path", "DU_grain"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    if "ID" not in df.columns:
        df["ID"] = df.index.astype(str)
    if "time" not in df.columns:
        df["time"] = ""

    # We keep size/weight fields only for dataset compatibility; baseline does NOT use them.
    if "size" not in df.columns:
        df["size"] = 0.0
    if "weight" not in df.columns:
        df["weight"] = 0.0

    df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    train_df = df[df["_split"] == "train"].copy()
    val_df = df[df["_split"] == "val"].copy()
    if len(train_df) == 0 or len(val_df) == 0:
        raise ValueError(f"Empty train/val. split counts: {df['_split'].value_counts().to_dict()}")

    # Save phy_stats.json to match your existing artifact structure (even though unused here)
    phy_stats = compute_phy_stats(train_df)
    save_json(phy_stats, os.path.join(args.out_dir, "phy_stats.json"))

    tfm_train = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.1)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    tfm_eval = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    # IMPORTANT: use_physical=False (principle: baseline does not use your multimodal design)
    ds_train = MaizeRiskDataset(train_df, tfm_train, args.image_root, phy_stats, use_physical=False)
    ds_val = MaizeRiskDataset(val_df, tfm_eval, args.image_root, phy_stats, use_physical=False)

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(ds_val, batch_size=max(1, args.batch_size * 2), shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    cfg = SelectiveNetCfg(
        backbone=args.backbone,
        dropout=float(args.dropout),
        target_coverage=float(args.target_coverage),
        lambda_cov=float(args.lambda_cov),
        alpha_aux=float(args.alpha_aux),
    )

    model = SelectiveNet(cfg, pretrained=bool(args.pretrained)).to(args.device)
    optim = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=bool(args.amp))

    best_val = -1.0
    best_epoch = -1
    bad = 0
    logs = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()

        total_loss = total_sel = total_cov = total_pen = total_aux = 0.0
        n_seen = 0

        for batch in train_loader:
            x = batch["image"].to(args.device, non_blocking=True)
            y = batch["y"].to(args.device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            with autocast(enabled=bool(args.amp)):
                out = model(x, return_parts=True)
                loss, sel_risk, g_mean, cov_pen, aux_ce = selective_loss(
                    logits=out["logits"],
                    logits_aux=out["logits_aux"],
                    g=out["g"],
                    y=y,
                    target_cov=cfg.target_coverage,
                    lambda_cov=cfg.lambda_cov,
                    alpha_aux=cfg.alpha_aux,
                    label_smoothing=float(args.label_smoothing),
                )
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            bs = y.size(0)
            total_loss += float(loss.detach().cpu()) * bs
            total_sel += float(sel_risk.detach().cpu()) * bs
            total_cov += float(g_mean.detach().cpu()) * bs
            total_pen += float(cov_pen.detach().cpu()) * bs
            total_aux += float(aux_ce.detach().cpu()) * bs
            n_seen += bs

        train_loss = total_loss / max(1, n_seen)
        val_macro, val_micro = eval_val_f1(model, val_loader, args.device)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_sel_risk": float(total_sel / max(1, n_seen)),
            "train_mean_g": float(total_cov / max(1, n_seen)),
            "train_cov_pen": float(total_pen / max(1, n_seen)),
            "train_aux_ce": float(total_aux / max(1, n_seen)),
            "val_macro_f1": float(val_macro),
            "val_micro_f1": float(val_micro),
            "time_sec": float(time.time() - t0),
        }
        logs.append(row)
        pd.DataFrame(logs).to_csv(os.path.join(args.out_dir, "epoch_log.csv"), index=False)

        # Save last
        torch.save({"model": model.state_dict(), "epoch": epoch, "cfg": cfg.__dict__},
                   os.path.join(args.out_dir, "checkpoints", "last.pt"))

        # Best by val_macro_f1 (same criterion as your RiMS)
        if val_macro > best_val + 1e-6:
            best_val = val_macro
            best_epoch = epoch
            bad = 0
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "cfg": cfg.__dict__,
                "best_val_macro_f1": float(best_val),
                "phy_stats": phy_stats,
            }, os.path.join(args.out_dir, "checkpoints", "best.pt"))
        else:
            bad += 1

        print(
            f"[SelectiveNet] epoch={epoch:03d} "
            f"loss={train_loss:.4f} mean_g={row['train_mean_g']:.4f} "
            f"val_macro_f1={val_macro:.4f} best={best_val:.4f} "
            f"patience={bad}/{args.patience}"
        )

        if bad >= args.patience:
            print("[INFO] Early stopping.")
            break

    save_json({
        "baseline": "SelectiveNet",
        "script": "baseline1_selectivenet_train.py",
        "csv_path": args.csv_path,
        "split_col": split_col,
        "cfg": cfg.__dict__,
        "train": {"epochs_ran": int(epoch), "best_epoch": int(best_epoch), "best_val_macro_f1": float(best_val)},
        "optim": {"lr": args.lr, "weight_decay": args.weight_decay, "batch_size": args.batch_size},
        "note": "Vision-only SelectiveNet baseline (no physical/gating/prototype/conflict).",
    }, os.path.join(args.out_dir, "config.json"))

    print("[DONE] training complete:", args.out_dir)


if __name__ == "__main__":
    main()
