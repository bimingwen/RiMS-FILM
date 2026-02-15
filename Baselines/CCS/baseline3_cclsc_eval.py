#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午9:19
# @Project  : Maize_CV
# @File     : baseline3_cclsc_eval.py
# baseline3_cclsc_eval.py
# Eval for CCL-SC baseline with RiMS-compatible outputs:
# - test_predictions.csv
# - test_embeddings.npy
# - risk_coverage_curve_test.csv (score=prob_high by default)
# - confusion matrices
# - test_summary.json (macro/micro/aurc_missed_high/recall@B)

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Baseline 3 (CCL-SC) unified EVAL script.
Goal: make outputs/metrics/curve budgets consistent with rims_eval.py.
"""

from __future__ import annotations
import argparse, os, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix

import timm
from PIL import Image

from rims_utils import (
    pick_split_col, normalize_split_value, map_du_to_risk,
    save_json, f1_metrics, confusion_to_csv,
    make_risk_coverage_curve, aurc_from_curve
)

# ----------------------------
# Model (must match training)
# ----------------------------

class CCLSCNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=0
        )
        d = self.backbone.num_features
        self.feat = torch.nn.Linear(d, 768)
        self.cls = torch.nn.Linear(768, 3)
        self.proj = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(768, 128))

    def forward(self, x):
        h = self.backbone(x)
        f = self.feat(h)
        logits = self.cls(f)
        z = F.normalize(self.proj(f), dim=1)
        return logits, z


# ----------------------------
# Dataset
# ----------------------------

class VisionDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, tfm, image_root: str):
        self.df = df.reset_index(drop=True)
        self.tfm = tfm
        self.image_root = image_root

    def _path(self, p: str) -> str:
        return p if os.path.isabs(str(p)) else os.path.join(self.image_root, str(p))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(self._path(r["image_path"])).convert("RGB")
        x = self.tfm(img)
        y = int(r["risk_y"])
        meta = {
            "id": str(r["ID"]) if "ID" in r.index else str(i),
            "image_path": str(r["image_path"]),
            "DU_grain": str(r["DU_grain"]) if "DU_grain" in r.index else "",
            "time": str(r["time"]) if "time" in r.index else ""
        }
        return {"image": x, "y": torch.tensor(y, dtype=torch.long), **meta}


# ----------------------------
# Screening score (align style with RiMS)
# ----------------------------

def screening_score_from_policy_baseline3(probs: np.ndarray, policy: str) -> np.ndarray:
    """
    probs: (N,3) softmax
    policy:
      - prob_high: use P(y=high)
      - risk_score: expected risk (0/1/2)
      - entropy: predictive entropy
      - low_conf: 1 - max prob
    """
    probs = np.asarray(probs)
    conf = probs.max(axis=1)
    if policy == "prob_high":
        return probs[:, 2]
    if policy == "risk_score":
        return probs[:, 1] * 1.0 + probs[:, 2] * 2.0
    if policy == "entropy":
        p = np.clip(probs, 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=1)
    if policy == "low_conf":
        return 1.0 - conf
    raise ValueError(f"Unknown screen_policy: {policy}")


# ----------------------------
# Args (mirror rims_eval.py)
# ----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv_path', type=str, required=True)
    ap.add_argument('--image_root', type=str, default='')
    ap.add_argument('--run_dir', type=str, required=True)
    ap.add_argument('--ckpt_path', type=str, default='')
    ap.add_argument('--split_col', type=str, default='auto')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--img_size', type=int, default=224)

    # IMPORTANT: default budgets MUST MATCH rims_eval.py
    ap.add_argument(
        '--budgets',
        type=str,
        default='0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.18,0.20,0.25,0.30'
    )

    ap.add_argument(
        '--screen_policy',
        type=str,
        default='prob_high',
        choices=['prob_high', 'risk_score', 'entropy', 'low_conf'],
        help="Screening policy for fixed-budget curve."
    )

    ap.add_argument('--export_val', type=int, default=1)
    ap.add_argument('--report_budgets', type=str, default='0.05,0.10,0.20,0.30',
                    help='budgets (coverage) to report recall_high@B in summary json')

    ap.add_argument('--save_embeddings', type=int, default=1,
                    help='1=save test embeddings (projection z) to .npy')
    ap.add_argument('--embed_norm', type=str, default='none', help='none|l2')

    return ap.parse_args()


# ----------------------------
# Predict (match RiMS style)
# ----------------------------

@torch.no_grad()
def predict(model: CCLSCNet, loader: DataLoader, device: str,
            save_embeddings: bool = False, embed_norm: str = "none"):
    model.eval()
    probs_all, y_all, pred_all = [], [], []
    z_all = []
    meta_rows = []

    for batch in loader:
        x = batch['image'].to(device, non_blocking=True)
        y = batch['y'].to(device, non_blocking=True)

        logits, z = model(x)

        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        probs_np = probs.detach().cpu().numpy()
        y_np = y.detach().cpu().numpy().astype(int)
        pred_np = pred.detach().cpu().numpy().astype(int)

        probs_all.append(probs_np); y_all.append(y_np); pred_all.append(pred_np)
        z_all.append(z.detach().cpu().numpy())

        for i in range(len(y_np)):
            meta_rows.append({
                'id': batch['id'][i],
                'image_path': batch['image_path'][i],
                'DU_grain': batch['DU_grain'][i],
                'time': batch['time'][i],
            })

    probs_all = np.concatenate(probs_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    pred_all = np.concatenate(pred_all, axis=0)
    z_all = np.concatenate(z_all, axis=0)

    # embedding normalization for geometry analysis (optional)
    if save_embeddings:
        if embed_norm == "l2":
            z_all = z_all / (np.linalg.norm(z_all, axis=1, keepdims=True) + 1e-12)
        return meta_rows, y_all, pred_all, probs_all, z_all

    return meta_rows, y_all, pred_all, probs_all, None


def build_predictions_table_baseline3(meta_rows, probs, y_true, y_pred):
    """
    Make a RiMS-like predictions table with common columns used in downstream plots:
      id, image_path, DU_grain, risk_label, prob_low/prob_medium/prob_high, pred_risk,
      conf, entropy, risk_score, time
    """
    df = pd.DataFrame(meta_rows)
    df["risk_label"] = y_true.astype(int)
    df["prob_low"] = probs[:, 0]
    df["prob_medium"] = probs[:, 1]
    df["prob_high"] = probs[:, 2]
    df["pred_risk"] = y_pred.astype(int)

    conf = probs.max(axis=1)
    p = np.clip(probs, 1e-12, 1.0)
    entropy = -(p * np.log(p)).sum(axis=1)
    risk_score = probs[:, 1] * 1.0 + probs[:, 2] * 2.0

    df["conf"] = conf
    df["entropy"] = entropy
    df["risk_score"] = risk_score
    if "time" not in df.columns:
        df["time"] = ""
    return df


def main():
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)

    ckpt_path = args.ckpt_path or os.path.join(args.run_dir, 'checkpoints', 'best.pt')
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    df = pd.read_csv(args.csv_path)
    split_col = pick_split_col(df, args.split_col)
    df['_split'] = df[split_col].apply(normalize_split_value)

    # Make sure these exist (match RiMS eval behavior)
    if 'ID' not in df.columns:
        df['ID'] = df.index.astype(str)
    if 'time' not in df.columns:
        df['time'] = ''
    if 'DU_grain' not in df.columns:
        df['DU_grain'] = ''

    # unified risk mapping (same as RiMS)
    if "risk_label" in df.columns:
        df['risk_y'] = df['risk_label'].astype(int)
    else:
        df['risk_y'] = df['DU_grain'].apply(map_du_to_risk).astype(int)

    val_df = df[df['_split'] == 'val'].copy()
    test_df = df[df['_split'] == 'test'].copy()

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    ds_val = VisionDataset(val_df, tfm, args.image_root)
    ds_test = VisionDataset(test_df, tfm, args.image_root)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)

    model = CCLSCNet()
    state = torch.load(ckpt_path, map_location='cpu')
    # allow state dict saved directly or nested
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    state = {k.replace('module.', ''): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.to(args.device); model.eval()

    budgets = sorted(set(float(x) for x in args.budgets.split(',') if x.strip()))
    report_bs = [float(x) for x in args.report_budgets.split(',') if x.strip()]

    def export_split(split_name: str, loader: DataLoader, n_df: int):
        meta_rows, y, y_hat, probs, z_all = predict(
            model, loader, args.device,
            save_embeddings=bool(args.save_embeddings),
            embed_norm=str(args.embed_norm)
        )

        pred_df = build_predictions_table_baseline3(
            meta_rows=meta_rows, probs=probs, y_true=y, y_pred=y_hat
        )
        pred_df.to_csv(os.path.join(args.run_dir, f'{split_name}_predictions.csv'), index=False)

        # embeddings + strict row_id alignment (same pattern as RiMS)
        if args.save_embeddings and (z_all is not None):
            pred_df2 = pred_df.copy()
            pred_df2["row_id"] = np.arange(len(pred_df2), dtype=int)
            pred_df2.to_csv(os.path.join(args.run_dir, f'{split_name}_predictions_with_rowid.csv'), index=False)
            np.save(os.path.join(args.run_dir, f'{split_name}_embeddings.npy'), z_all.astype(np.float32))

        cm = confusion_matrix(y, y_hat, labels=[0, 1, 2])
        confusion_to_csv(
            cm,
            os.path.join(args.run_dir, f'confusion_matrix_counts_{split_name}.csv'),
            os.path.join(args.run_dir, f'confusion_matrix_normalized_{split_name}.csv')
        )
        met = f1_metrics(y, y_hat)

        # screening score + curve + aurc (align with RiMS)
        scores = screening_score_from_policy_baseline3(probs, args.screen_policy)
        curve = make_risk_coverage_curve(scores, y, budgets)
        curve.to_csv(os.path.join(args.run_dir, f'risk_coverage_curve_{split_name}.csv'), index=False)
        aurc = aurc_from_curve(curve)

        recall_at, missed_at = {}, {}
        for b in report_bs:
            idx = (curve['coverage'] - b).abs().idxmin()
            row = curve.loc[idx]
            recall_at[f"recall_high@{int(round(b * 100))}%"] = float(row['recall_high'])
            missed_at[f"missed_high@{int(round(b * 100))}%"] = float(row['missed_high_rate'])

        save_json({
            'baseline': 'CCL-SC',
            'split': split_name,
            'screening': {'policy': args.screen_policy},
            **met,
            'aurc_missed_high': float(aurc),
            'recall_at_budget': recall_at,
            'missed_at_budget': missed_at,
            f'n_{split_name}': int(n_df),
            'ckpt_path': ckpt_path,
            'budgets': budgets,
        }, os.path.join(args.run_dir, f'{split_name}_summary.json'))

    if args.export_val:
        export_split("val", val_loader, len(val_df))
    export_split("test", test_loader, len(test_df))

    print('[DONE] exported outputs to:', args.run_dir)


if __name__ == '__main__':
    main()
