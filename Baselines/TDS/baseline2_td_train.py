#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午3:32
# @Project  : Maize_CV
# @File     : baseline2_td_train.py
# baseline2_td_train.py
from __future__ import annotations
import argparse, os, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision import transforms
from sklearn.metrics import f1_score

import timm
from rims_utils import (
    pick_split_col, normalize_split_value, map_du_to_risk,
    compute_phy_stats, save_json, MaizeRiskDataset
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True)
    ap.add_argument("--image_root", default="")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--backbone", default="swin_tiny_patch4_window7_224")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "checkpoints"), exist_ok=True)

    df = pd.read_csv(args.csv_path)
    split_col = pick_split_col(df, "auto")
    df["_split"] = df[split_col].apply(normalize_split_value)
    df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    train_df = df[df["_split"] == "train"]
    val_df = df[df["_split"] == "val"]

    phy_stats = compute_phy_stats(train_df)
    save_json(phy_stats, os.path.join(args.out_dir, "phy_stats.json"))

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406),
                             std=(0.229,0.224,0.225)),
    ])

    ds_train = MaizeRiskDataset(train_df, tfm, args.image_root, phy_stats, use_physical=False)
    ds_val = MaizeRiskDataset(val_df, tfm, args.image_root, phy_stats, use_physical=False)

    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size)

    model = timm.create_model(args.backbone, pretrained=True, num_classes=3)
    model.to(args.device)

    optim = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    logs = []
    best_val = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in train_loader:
            x = batch["image"].to(args.device)
            y = batch["y"].to(args.device)
            optim.zero_grad()
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            optim.step()

        # val
        model.eval()
        ys, yh = [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["image"].to(args.device)
                y = batch["y"].to(args.device)
                logits = model(x)
                pred = logits.argmax(dim=1)
                ys.append(y.cpu().numpy())
                yh.append(pred.cpu().numpy())

        ys = np.concatenate(ys)
        yh = np.concatenate(yh)
        macro = float(f1_score(ys, yh, average="macro"))

        logs.append({"epoch": epoch, "val_macro_f1": macro})
        pd.DataFrame(logs).to_csv(os.path.join(args.out_dir, "epoch_log.csv"), index=False)

        # save checkpoints for dynamics
        if epoch % args.save_every == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, "checkpoints", f"epoch_{epoch}.pt"))

        # best
        if macro > best_val:
            best_val = macro
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, "checkpoints", "best.pt"))

        print(f"[TD] epoch={epoch} val_macro_f1={macro:.4f}")

    save_json({
        "baseline": "TrainingDynamicsSelective",
        "note": "Vision-only baseline using training dynamics disagreement",
    }, os.path.join(args.out_dir, "config.json"))


if __name__ == "__main__":
    main()
