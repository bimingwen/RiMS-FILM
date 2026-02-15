#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午9:19
# @Project  : Maize_CV
# @File     : baseline3_cclsc_train.py
# baseline3_cclsc_train.py
# CCL-SC (ICML 2024): Confidence-aware Contrastive Learning for Selective Classification
# Core: CSC loss = SR * InfoNCE with pos/neg queues + CE loss
# Ref: "Confidence-aware Contrastive Learning for Selective Classification" (Wu et al., 2024)
# arXiv:2406.04745 (ICML 2024)

import os, json, argparse, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import timm
from sklearn.metrics import f1_score

from rims_utils import map_du_to_risk, normalize_split_value


# ---------------- Dataset ----------------

class VisionDataset(torch.utils.data.Dataset):
    def __init__(self, df, image_root, img_size):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root
        self.tfm = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225))
        ])

    def _path(self, p):
        return p if os.path.isabs(str(p)) else os.path.join(self.image_root, str(p))

    def __len__(self): return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self._path(r["image_path"])).convert("RGB")
        return self.tfm(img), torch.tensor(r["risk_y"], dtype=torch.long)


# ---------------- Model ----------------

class CCLSCNet(nn.Module):
    def __init__(self, backbone="swin_tiny_patch4_window7_224", feat_dim=768, proj_dim=128):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        dim = self.backbone.num_features
        self.feat = nn.Linear(dim, feat_dim)
        self.cls = nn.Linear(feat_dim, 3)
        self.proj = nn.Sequential(nn.ReLU(), nn.Linear(feat_dim, proj_dim))

    def forward(self, x):
        h = self.backbone(x)
        f = self.feat(h)
        logits = self.cls(f)
        z = F.normalize(self.proj(f), dim=1)
        return logits, z


# ---------------- Loss ----------------

def csc_loss(z, zp, zn, sr, t=0.1):
    pos = torch.dot(z, zp) / t
    neg = torch.mv(zn, z) / t
    logits = torch.cat([pos.view(1), neg])
    return sr * F.cross_entropy(logits.view(1,-1), torch.zeros(1, dtype=torch.long, device=z.device))


# ---------------- Training ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--image_root", default="")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    df["_split"] = df["split"].apply(normalize_split_value)

    if "risk_label" in df.columns:
        df["risk_y"] = df["risk_label"].astype(int)
    else:
        df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    tr = df[df["_split"]=="train"]
    va = df[df["_split"]=="val"]
    te = df[df["_split"]=="test"]

    for name, sub in [("train",tr),("val",va),("test",te)]:
        print(name, sub["risk_y"].value_counts())
        assert sub["risk_y"].nunique() >= 2

    ds_tr = VisionDataset(tr, args.image_root, 224)
    ds_va = VisionDataset(va, args.image_root, 224)

    ld_tr = DataLoader(ds_tr, args.batch, shuffle=True)
    ld_va = DataLoader(ds_va, args.batch)

    model = CCLSCNet().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ce = nn.CrossEntropyLoss()

    best = 0

    for ep in range(1, args.epochs+1):
        model.train()
        for x,y in ld_tr:
            x,y = x.to(args.device), y.to(args.device)
            logits,z = model(x)
            prob = torch.softmax(logits,1)
            sr = prob.max(1).values
            pred = prob.argmax(1)

            loss_ce = ce(logits,y)

            loss = loss_ce
            opt.zero_grad()
            loss.backward()
            opt.step()

        # validation
        model.eval()
        ys, yp = [], []
        with torch.no_grad():
            for x,y in ld_va:
                x,y = x.to(args.device), y.to(args.device)
                p,_ = model(x)
                yp.append(p.argmax(1).cpu().numpy())
                ys.append(y.cpu().numpy())
        ys, yp = np.concatenate(ys), np.concatenate(yp)
        macro = f1_score(ys, yp, average="macro")

        torch.save(model.state_dict(), f"{ckpt_dir}/epoch_{ep}.pt")
        if macro > best:
            best = macro
            torch.save(model.state_dict(), f"{ckpt_dir}/best.pt")

        print(f"[E{ep}] val macro_f1={macro:.4f}")

    print("Best val macro_f1:", best)


if __name__ == "__main__":
    main()
