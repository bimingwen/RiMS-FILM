#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/4 下午8:14
# @Project  : Maize_CV
# @File     : baseline_ts_kmeans_finetune_v2.py
"""
Baseline A1-b (FULL, unified): Fine-tune Swin-T (Stage-1) + KMeans stratification with K sweep & val selection (Stage-2).

This script MERGES:
- Stage-1 supervised fine-tuning + early stopping + checkpointing (from baseline_ts_kmeans_finetune.py)
- Stage-2 embedding extraction + (optional) physical concat + L2 normalize + K sweep + val-based K selection (from v2)

Why this exists:
- For paper/open-source reproducibility, users should be able to run A1-b from scratch in ONE command,
  without manually producing --ckpt_path beforehand.

Key points:
- Location feature is NOT used.
- Physical features (size, weight) are optional and ONLY used for Stage-2 clustering feature space.
- K is selected on VAL by either:
    (a) minimizing val AURC of missed_high_rate vs coverage (default), or
    (b) maximizing val macro-F1
- Cluster -> risk distribution uses Laplace smoothing (alpha=1.0 by default).

Outputs under out_dir/ (unified protocol):
  config.json
  epoch_log.csv
  checkpoints/best.pt
  k_sweep_val.csv
  val_predictions.csv
  test_predictions.csv
  val_summary.json
  test_summary.json
  confusion_matrix_counts_val.csv
  confusion_matrix_normalized_val.csv
  confusion_matrix_counts.csv
  confusion_matrix_normalized.csv
  risk_coverage_curve_val.csv
  risk_coverage_curve_test.csv

Example (from scratch):
  python baseline_ts_kmeans_full_v2.py ^
    --csv_path D:\data\merged_maize_dataset.csv ^
    --out_dir  D:\runs\A1b_full_v2 ^
    --image_root D:\data\images ^
    --k_list 10,20,50,100 ^
    --select_k_by aurc_missed_high ^
    --embed_normalize 1 ^
    --use_physical 0

Example (reuse an existing checkpoint to skip training):
  python baseline_ts_kmeans_full_v2.py ^
    --csv_path ... --out_dir ... ^
    --reuse_ckpt 1

Author: merged for RiMS project (2026-02)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.metrics import f1_score, confusion_matrix

try:
    import timm
except Exception:
    timm = None

from torchvision import transforms


# ============================
# Risk mapping (8-class -> 3 strata)
# ============================
HIGH_SET = {"F&S", "SD", "MY", "AP"}
MED_SET  = {"IM", "BN", "HD"}
LOW_SET  = {"NOR"}

RISK2ID = {"low": 0, "medium": 1, "high": 2}
ID2RISK = {v: k for k, v in RISK2ID.items()}


def map_du_to_risk(du: str) -> int:
    du = str(du).strip().replace(" ", "")
    if du in HIGH_SET:
        return RISK2ID["high"]
    if du in MED_SET:
        return RISK2ID["medium"]
    if du in LOW_SET:
        return RISK2ID["low"]
    raise ValueError(f"Unknown DU_grain label: {du}")


# ============================
# Utilities
# ============================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def normalize_split_value(x: str) -> str:
    s = str(x).strip().lower()
    if s in ["train", "tr"]:
        return "train"
    if s in ["val", "valid", "validation", "dev"]:
        return "val"
    if s in ["test", "te"]:
        return "test"
    return s


def pick_split_col(df: pd.DataFrame, arg: str) -> str:
    if arg != "auto":
        if arg not in df.columns:
            raise ValueError(f"--split_col={arg} not found in CSV columns")
        return arg
    if "split" in df.columns:
        return "split"
    if "split_type" in df.columns:
        return "split_type"
    raise ValueError("No split column found: expected 'split' or 'split_type'.")


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, eps)


def entropy_np(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(probs, eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def probs_to_pred(probs: np.ndarray) -> np.ndarray:
    return probs.argmax(axis=1).astype(np.int64)


def probs_to_risk_score(probs: np.ndarray) -> np.ndarray:
    w = np.array([0.0, 1.0, 2.0], dtype=np.float32).reshape(1, 3)
    return (probs * w).sum(axis=1)


# ============================
# Dataset
# ============================
class MaizeRiskDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: str, img_size: int, training: bool):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root or ""
        self.img_size = img_size
        self.training = training

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

        if training:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self):
        return len(self.df)

    def _resolve_path(self, p: str) -> str:
        p = str(p)
        # absolute windows "C:\"
        if os.path.isabs(p) or (len(p) > 2 and p[1] == ":" and (p[2] in ["\\", "/"])):
            return p
        return os.path.join(self.image_root, p) if self.image_root else p

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(row["image_path"])
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to open image: {img_path} ({e})")

        x = self.tf(img)
        y = int(row["risk_y"])
        return {
            "id": str(row["ID"]),
            "image_path": str(row["image_path"]),
            "du_grain": str(row.get("DU_grain", "")),
            "time": str(row.get("time", "")),
            "size": float(row.get("size", 0.0)),
            "weight": float(row.get("weight", 0.0)),
            "x": x,
            "y": y,
        }


# ============================
# Model
# ============================
class SwinRiskModel(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        if timm is None:
            raise RuntimeError("timm is not available. Please install timm (pip install timm).")
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

    @torch.no_grad()
    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)  # [B,L,C] or [B,C,H,W] or [B,C]
        if feats.dim() == 3:
            emb = feats.mean(dim=1)
        elif feats.dim() == 4:
            emb = feats.mean(dim=(2, 3))
        else:
            emb = feats
        return emb


def save_checkpoint(path: str, model: nn.Module, meta: dict):
    ensure_dir(os.path.dirname(path))
    torch.save({"model_state": model.state_dict(), **meta}, path)


def load_checkpoint(model: nn.Module, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", None)
    if state is None:
        # compatible with other formats
        if "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model" in ckpt:
            state = ckpt["model"]
        else:
            state = ckpt
    # strip "module."
    new_state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(new_state, strict=False)
    return ckpt, missing, unexpected


# ============================
# Stage-1: finetune
# ============================
@torch.no_grad()
def infer_logits(model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool):
    model.eval()
    all_logits, all_y = [], []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].detach().cpu().numpy()
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(x)
        all_logits.append(logits.detach().cpu().float().numpy())
        all_y.append(y)
    return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0)


def macro_f1_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    y_pred = logits.argmax(axis=1)
    return float(f1_score(y_true, y_pred, average="macro"))


def train_finetune(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    fp16: bool,
    ckpt_path: str,
    epoch_log_csv: str,
) -> Tuple[str, float]:
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    use_amp = fp16 and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_f1 = -1.0
    bad = 0

    ensure_dir(os.path.dirname(epoch_log_csv))
    with open(epoch_log_csv, "w", encoding="utf-8") as f:
        f.write("epoch,train_loss,val_macro_f1,is_best,best_val_macro_f1\n")

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, n_seen = 0.0, 0

        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += float(loss.detach().cpu()) * int(x.size(0))
            n_seen += int(x.size(0))

        train_loss = running_loss / max(1, n_seen)

        val_logits, val_y = infer_logits(model, val_loader, device, use_amp=use_amp)
        val_f1 = macro_f1_from_logits(val_logits, val_y)

        is_best = 0
        if val_f1 > best_f1 + 1e-6:
            best_f1 = val_f1
            bad = 0
            is_best = 1
            save_checkpoint(
                ckpt_path,
                model,
                meta={"best_val_macro_f1": best_f1, "best_epoch": epoch},
            )
        else:
            bad += 1

        print(f"[Stage1][Epoch {epoch:03d}] train_loss={train_loss:.6f} val_macroF1={val_f1:.6f} best={best_f1:.6f}")

        with open(epoch_log_csv, "a", encoding="utf-8") as f:
            f.write(f"{epoch},{train_loss:.8f},{val_f1:.8f},{is_best},{best_f1:.8f}\n")

        if bad >= patience:
            print(f"[Stage1] Early stopping at epoch {epoch} (best val_macroF1={best_f1:.6f}).")
            break

    ckpt, _, _ = load_checkpoint(model, ckpt_path)
    model.to(device).eval()
    return ckpt_path, float(ckpt.get("best_val_macro_f1", best_f1))


# ============================
# Stage-2: embeddings + KMeans (K sweep)
# ============================
@torch.no_grad()
def extract_embeddings(model: SwinRiskModel, loader: DataLoader, device: torch.device, fp16: bool):
    model.eval()
    use_amp = fp16 and (device.type == "cuda")
    embs, ys, metas = [], [], []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            emb = model.extract_embedding(x)
        emb = emb.detach().cpu().float().numpy().astype(np.float32)
        y = batch["y"].detach().cpu().numpy().astype(np.int64)

        embs.append(emb)
        ys.append(y)

        for i in range(len(y)):
            metas.append({
                "id": batch["id"][i],
                "image_path": batch["image_path"][i],
                "DU_grain": batch["du_grain"][i],
                "time": batch["time"][i],
                "size": float(batch["size"][i]),
                "weight": float(batch["weight"][i]),
            })
    return np.concatenate(embs, axis=0), np.concatenate(ys, axis=0), metas


def get_physical_stats(train_df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    stats = {}
    for col in ["size", "weight"]:
        v = pd.to_numeric(train_df[col], errors="coerce").to_numpy()
        mu = float(np.nanmean(v))
        sd = float(np.nanstd(v) + 1e-8)
        stats[col] = (mu, sd)
    return stats


def add_physical_features(df: pd.DataFrame, stats: Dict[str, Tuple[float, float]]) -> np.ndarray:
    feats = []
    for col in ["size", "weight"]:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy().astype(np.float32)
        mu, sd = stats[col]
        v = (v - mu) / sd
        v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        feats.append(v.reshape(-1, 1))
    return np.concatenate(feats, axis=1).astype(np.float32)


def fit_kmeans(X_train: np.ndarray, k: int, algo: str, n_init: int, random_state: int):
    if algo == "minibatch_kmeans":
        km = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=4096, n_init=n_init, max_iter=200)
    else:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, max_iter=300)
    km.fit(X_train)
    return km


def build_cluster_risk_probs(cluster_ids: np.ndarray, y_train: np.ndarray, k: int, alpha: float = 1.0) -> np.ndarray:
    probs = np.zeros((k, 3), dtype=np.float32)
    for c in range(k):
        idx = (cluster_ids == c)
        cnt = np.bincount(y_train[idx], minlength=3).astype(np.float32)
        cnt = cnt + alpha
        probs[c] = cnt / cnt.sum()
    return probs


def make_risk_coverage_curve(risk_score: np.ndarray, y_true: np.ndarray, budgets: List[float]) -> pd.DataFrame:
    n = len(y_true)
    is_high = (y_true == RISK2ID["high"]).astype(int)
    total_high = int(is_high.sum())
    order = np.argsort(-risk_score)

    rows = []
    for cov in budgets:
        k = int(round(cov * n))
        k = max(0, min(n, k))
        picked = order[:k]
        tp_high = int(is_high[picked].sum())
        fn_high = total_high - tp_high
        recall_high = tp_high / total_high if total_high > 0 else 0.0
        precision_high = tp_high / k if k > 0 else 0.0
        missed_high_rate = fn_high / total_high if total_high > 0 else 0.0
        rows.append({
            "coverage": float(cov),
            "budget_k": int(k),
            "total": int(n),
            "total_high": int(total_high),
            "tp_high": int(tp_high),
            "fn_high": int(fn_high),
            "recall_high": float(recall_high),
            "precision_high": float(precision_high),
            "missed_high_rate": float(missed_high_rate),
        })
    return pd.DataFrame(rows)


def aurc_from_curve(df_curve: pd.DataFrame) -> float:
    x = df_curve["coverage"].to_numpy()
    y = df_curve["missed_high_rate"].to_numpy()
    if len(x) < 2:
        return float("nan")
    return float(np.trapz(y, x))


def eval_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro")),
    }


def confusion_to_csv(cm: np.ndarray, out_counts: str, out_norm: str):
    idx = ["low", "medium", "high"]
    df_counts = pd.DataFrame(cm, index=idx, columns=idx)
    df_counts.to_csv(out_counts, index=True)
    row_sum = cm.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = np.divide(cm, row_sum, where=row_sum != 0)
    df_norm = pd.DataFrame(cm_norm, index=idx, columns=idx)
    df_norm.to_csv(out_norm, index=True)


def save_predictions_csv(out_csv: str, metas: List[Dict], y_true: np.ndarray, probs: np.ndarray, cluster_id: np.ndarray, split_name: str):
    pred = probs_to_pred(probs)
    conf = probs.max(axis=1)
    ent = entropy_np(probs)
    risk_score = probs_to_risk_score(probs)

    rows = []
    for i, m in enumerate(metas):
        rows.append({
            "id": m["id"],
            "image_path": m["image_path"],
            "DU_grain": m["DU_grain"],
            "risk_label": int(y_true[i]),
            "risk_label_name": ID2RISK[int(y_true[i])],
            "split": split_name,
            "cluster_id": int(cluster_id[i]),
            "prob_low": float(probs[i, 0]),
            "prob_medium": float(probs[i, 1]),
            "prob_high": float(probs[i, 2]),
            "pred_risk": int(pred[i]),
            "pred_risk_name": ID2RISK[int(pred[i])],
            "conf": float(conf[i]),
            "entropy": float(ent[i]),
            "risk_score": float(risk_score[i]),
            "time": m.get("time", ""),
            "size": float(m.get("size", 0.0)),
            "weight": float(m.get("weight", 0.0)),
        })
    pd.DataFrame(rows).to_csv(out_csv, index=False)


@dataclass
class Stage1Cfg:
    backbone: str
    img_size: int
    batch_size: int
    num_workers: int
    epochs: int
    lr: float
    weight_decay: float
    patience: int
    seed: int
    fp16: bool


@dataclass
class Stage2Cfg:
    use_physical: bool
    embed_normalize: bool
    k_list: List[int]
    select_k_by: str
    cluster_algo: str
    n_init: int
    random_state: int
    budgets: List[float]
    laplace_alpha: float


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--csv_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--image_root", type=str, default="")
    ap.add_argument("--split_col", type=str, default="auto", help="auto|split|split_type")

    # stage1
    ap.add_argument("--backbone", type=str, default="swin_tiny_patch4_window7_224")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fp16", type=int, default=1)

    # checkpoint control
    ap.add_argument("--reuse_ckpt", type=int, default=0, help="1: if out_dir/checkpoints/best.pt exists, skip finetune and reuse it.")
    ap.add_argument("--ckpt_path", type=str, default="", help="Optional: explicitly point to an existing checkpoint to reuse.")

    # stage2
    ap.add_argument("--use_physical", type=int, default=0)
    ap.add_argument("--embed_normalize", type=int, default=1)
    ap.add_argument("--k_list", type=str, default="10,20,50,100")
    ap.add_argument("--select_k_by", type=str, default="aurc_missed_high", choices=["aurc_missed_high", "macro_f1"])
    ap.add_argument("--cluster_algo", type=str, default="kmeans", choices=["kmeans", "minibatch_kmeans"])
    ap.add_argument("--n_init", type=int, default=10)
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--laplace_alpha", type=float, default=1.0)
    ap.add_argument("--budgets", type=str, default="0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.18,0.20,0.25,0.30")

    return ap.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.out_dir)
    ensure_dir(os.path.join(args.out_dir, "checkpoints"))

    df = pd.read_csv(args.csv_path)

    split_col = pick_split_col(df, args.split_col)
    df["_split"] = df[split_col].apply(normalize_split_value)

    if "time" not in df.columns:
        df["time"] = ""
    if "size" not in df.columns:
        df["size"] = 0.0
    if "weight" not in df.columns:
        df["weight"] = 0.0
    for c in ["ID", "image_path", "DU_grain"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column: {c}")

    df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    train_df = df[df["_split"] == "train"].copy()
    val_df   = df[df["_split"] == "val"].copy()
    test_df  = df[df["_split"] == "test"].copy()

    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"Expected non-empty train/val/test splits. Got train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    stage1_cfg = Stage1Cfg(
        backbone=args.backbone,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        fp16=bool(args.fp16),
    )
    stage2_cfg = Stage2Cfg(
        use_physical=bool(args.use_physical),
        embed_normalize=bool(args.embed_normalize),
        k_list=[int(x) for x in args.k_list.split(",") if x.strip()],
        select_k_by=args.select_k_by,
        cluster_algo=args.cluster_algo,
        n_init=int(args.n_init),
        random_state=int(args.random_state),
        budgets=sorted(set(float(x) for x in args.budgets.split(",") if x.strip())),
        laplace_alpha=float(args.laplace_alpha),
    )

    save_json(os.path.join(args.out_dir, "config.json"), {
        "baseline": "A1-b_FULL_FT_TS_KMeans_v2",
        "split_col": split_col,
        "stage1": asdict(stage1_cfg),
        "stage2": asdict(stage2_cfg),
        "notes": {"location_used": False, "physical_used_in_stage1": False}
    })

    set_seed(stage1_cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = MaizeRiskDataset(train_df, args.image_root, stage1_cfg.img_size, training=True)
    val_ds   = MaizeRiskDataset(val_df, args.image_root, stage1_cfg.img_size, training=False)
    test_ds  = MaizeRiskDataset(test_df, args.image_root, stage1_cfg.img_size, training=False)

    train_loader = DataLoader(train_ds, batch_size=stage1_cfg.batch_size, shuffle=True,
                              num_workers=stage1_cfg.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=stage1_cfg.batch_size, shuffle=False,
                              num_workers=stage1_cfg.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=stage1_cfg.batch_size, shuffle=False,
                              num_workers=stage1_cfg.num_workers, pin_memory=True)

    default_ckpt = os.path.join(args.out_dir, "checkpoints", "best.pt")
    ckpt_path = args.ckpt_path.strip() or default_ckpt

    model = SwinRiskModel(stage1_cfg.backbone, num_classes=3, pretrained=True)

    did_train = False
    if args.reuse_ckpt == 1 and os.path.exists(ckpt_path):
        print(f"[Stage1] Reusing checkpoint: {ckpt_path}")
        ckpt, _, _ = load_checkpoint(model, ckpt_path)
        best_val_f1 = float(ckpt.get("best_val_macro_f1", np.nan))
    else:
        print("[Stage1] Training from scratch (fine-tuning)...")
        epoch_log_csv = os.path.join(args.out_dir, "epoch_log.csv")
        ckpt_path, best_val_f1 = train_finetune(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=stage1_cfg.epochs,
            lr=stage1_cfg.lr,
            weight_decay=stage1_cfg.weight_decay,
            patience=stage1_cfg.patience,
            fp16=stage1_cfg.fp16,
            ckpt_path=default_ckpt,
            epoch_log_csv=epoch_log_csv,
        )
        did_train = True

    epoch_log_csv = os.path.join(args.out_dir, "epoch_log.csv")
    if (not os.path.exists(epoch_log_csv)) and (not did_train):
        with open(epoch_log_csv, "w", encoding="utf-8") as f:
            f.write("epoch,train_loss,val_macro_f1,is_best,best_val_macro_f1\n")
            f.write(f"0,NaN,NaN,1,{best_val_f1}\n")

    model.to(device).eval()

    print("[Stage2] Extracting embeddings...")
    train_loader_eval = DataLoader(train_ds, batch_size=stage1_cfg.batch_size, shuffle=False,
                                   num_workers=stage1_cfg.num_workers, pin_memory=True)

    emb_tr, y_tr, _ = extract_embeddings(model, train_loader_eval, device, fp16=stage1_cfg.fp16)
    emb_va, y_va, meta_va = extract_embeddings(model, val_loader, device, fp16=stage1_cfg.fp16)
    emb_te, y_te, meta_te = extract_embeddings(model, test_loader, device, fp16=stage1_cfg.fp16)

    if stage2_cfg.use_physical:
        stats = get_physical_stats(train_df)
        emb_tr = np.concatenate([emb_tr, add_physical_features(train_df, stats)], axis=1)
        emb_va = np.concatenate([emb_va, add_physical_features(val_df, stats)], axis=1)
        emb_te = np.concatenate([emb_te, add_physical_features(test_df, stats)], axis=1)

    if stage2_cfg.embed_normalize:
        emb_tr = l2_normalize_np(emb_tr)
        emb_va = l2_normalize_np(emb_va)
        emb_te = l2_normalize_np(emb_te)

    sweep_rows = []
    best_k = None
    best_score = None

    for k in stage2_cfg.k_list:
        print(f"[Stage2] K sweep: K={k} ...")
        km = fit_kmeans(emb_tr, k=k, algo=stage2_cfg.cluster_algo,
                        n_init=stage2_cfg.n_init, random_state=stage2_cfg.random_state)

        cid_tr = km.predict(emb_tr)
        cid_va = km.predict(emb_va)

        cluster_probs = build_cluster_risk_probs(cid_tr, y_tr, k=k, alpha=stage2_cfg.laplace_alpha)
        probs_va = cluster_probs[cid_va]
        ypred_va = probs_to_pred(probs_va)

        f1s = eval_f1(y_va, ypred_va)
        curve_va = make_risk_coverage_curve(probs_to_risk_score(probs_va), y_va, stage2_cfg.budgets)
        aurc_va = aurc_from_curve(curve_va)

        sweep_rows.append({
            "k": int(k),
            "val_macro_f1": f1s["macro_f1"],
            "val_micro_f1": f1s["micro_f1"],
            "val_aurc_missed_high": float(aurc_va),
        })

        if stage2_cfg.select_k_by == "aurc_missed_high":
            score = aurc_va
            better = (best_score is None) or (score < best_score - 1e-12)
        else:
            score = f1s["macro_f1"]
            better = (best_score is None) or (score > best_score + 1e-12)

        if better:
            best_score = float(score)
            best_k = int(k)

    pd.DataFrame(sweep_rows).sort_values("k").to_csv(os.path.join(args.out_dir, "k_sweep_val.csv"), index=False)
    print(f"[Stage2] Selected K={best_k} by {stage2_cfg.select_k_by} (score={best_score}).")

    km = fit_kmeans(emb_tr, k=best_k, algo=stage2_cfg.cluster_algo,
                    n_init=stage2_cfg.n_init, random_state=stage2_cfg.random_state)

    cid_tr = km.predict(emb_tr)
    cid_va = km.predict(emb_va)
    cid_te = km.predict(emb_te)

    cluster_probs = build_cluster_risk_probs(cid_tr, y_tr, k=best_k, alpha=stage2_cfg.laplace_alpha)
    probs_va = cluster_probs[cid_va]
    probs_te = cluster_probs[cid_te]

    ypred_va = probs_to_pred(probs_va)
    ypred_te = probs_to_pred(probs_te)

    curve_va = make_risk_coverage_curve(probs_to_risk_score(probs_va), y_va, stage2_cfg.budgets)
    curve_te = make_risk_coverage_curve(probs_to_risk_score(probs_te), y_te, stage2_cfg.budgets)
    curve_va.to_csv(os.path.join(args.out_dir, "risk_coverage_curve_val.csv"), index=False)
    curve_te.to_csv(os.path.join(args.out_dir, "risk_coverage_curve_test.csv"), index=False)

    aurc_va = aurc_from_curve(curve_va)
    aurc_te = aurc_from_curve(curve_te)

    cm_va = confusion_matrix(y_va, ypred_va, labels=[0, 1, 2])
    cm_te = confusion_matrix(y_te, ypred_te, labels=[0, 1, 2])
    confusion_to_csv(cm_va,
                     os.path.join(args.out_dir, "confusion_matrix_counts_val.csv"),
                     os.path.join(args.out_dir, "confusion_matrix_normalized_val.csv"))
    confusion_to_csv(cm_te,
                     os.path.join(args.out_dir, "confusion_matrix_counts.csv"),
                     os.path.join(args.out_dir, "confusion_matrix_normalized.csv"))

    save_predictions_csv(os.path.join(args.out_dir, "val_predictions.csv"), meta_va, y_va, probs_va, cid_va, "val")
    save_predictions_csv(os.path.join(args.out_dir, "test_predictions.csv"), meta_te, y_te, probs_te, cid_te, "test")

    val_f1 = eval_f1(y_va, ypred_va)
    te_f1  = eval_f1(y_te, ypred_te)

    val_summary = {
        "baseline": "A1-b_FULL_FT_TS_KMeans_v2",
        "selected_k_by": stage2_cfg.select_k_by,
        "selected_k": int(best_k),
        "stage1": {
            "backbone": stage1_cfg.backbone,
            "best_ckpt": os.path.relpath(default_ckpt, args.out_dir) if os.path.exists(default_ckpt) else ckpt_path,
            "best_val_macro_f1": float(best_val_f1),
            "trained_from_scratch": bool(did_train),
        },
        "stage2": {
            "k_list": stage2_cfg.k_list,
            "use_physical": stage2_cfg.use_physical,
            "embed_normalize": stage2_cfg.embed_normalize,
            "cluster_algo": stage2_cfg.cluster_algo,
            "laplace_alpha": stage2_cfg.laplace_alpha,
        },
        **val_f1,
        "aurc_missed_high": float(aurc_va),
        "n_val": int(len(val_df)),
    }
    test_summary = {
        "baseline": "A1-b_FULL_FT_TS_KMeans_v2",
        "selected_k_by": stage2_cfg.select_k_by,
        "selected_k": int(best_k),
        "stage1": {
            "backbone": stage1_cfg.backbone,
            "best_ckpt": os.path.relpath(default_ckpt, args.out_dir) if os.path.exists(default_ckpt) else ckpt_path,
            "best_val_macro_f1": float(best_val_f1),
            "trained_from_scratch": bool(did_train),
        },
        "stage2": {
            "k_list": stage2_cfg.k_list,
            "use_physical": stage2_cfg.use_physical,
            "embed_normalize": stage2_cfg.embed_normalize,
            "cluster_algo": stage2_cfg.cluster_algo,
            "laplace_alpha": stage2_cfg.laplace_alpha,
        },
        **te_f1,
        "aurc_missed_high": float(aurc_te),
        "n_test": int(len(test_df)),
    }

    save_json(os.path.join(args.out_dir, "val_summary.json"), val_summary)
    save_json(os.path.join(args.out_dir, "test_summary.json"), test_summary)

    print("\n[DONE]")
    print(f"Selected K={best_k} by {stage2_cfg.select_k_by}")
    print(f"VAL macro-F1: {val_summary['macro_f1']:.6f} | VAL AURC(missed_high): {val_summary['aurc_missed_high']:.6f}")
    print(f"TEST macro-F1: {test_summary['macro_f1']:.6f} | TEST AURC(missed_high): {test_summary['aurc_missed_high']:.6f}")


if __name__ == "__main__":
    main()
