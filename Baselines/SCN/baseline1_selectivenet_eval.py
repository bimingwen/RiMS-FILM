#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午2:52
# @Project  : Maize_CV
# @File     : baseline1_selectivenet_eval.py
# baseline1_selectivenet_eval.py
from __future__ import annotations
import argparse, os, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix

from baseline1_selectivenet_model import SelectiveNet, SelectiveNetCfg
from rims_utils import (
    pick_split_col, normalize_split_value, map_du_to_risk,
    save_json, MaizeRiskDataset, f1_metrics,
    confusion_to_csv, make_risk_coverage_curve, aurc_from_curve,
    build_predictions_table, probs_to_risk_score
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True)
    ap.add_argument("--image_root", default="")
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--ckpt_path", default="")

    ap.add_argument("--split_col", default="auto")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    ap.add_argument("--export_val", type=int, default=1)
    ap.add_argument("--budgets", default="0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.18,0.20,0.25,0.30")
    ap.add_argument("--report_budgets", default="0.05,0.10,0.20,0.30")

    # Screening policy for this baseline:
    #  - reject_score: 1-g (closest to SelectiveNet principle)
    #  - prob_high / risk_score: optional for analysis (not the baseline principle)
    ap.add_argument("--screen_policy", default="reject_score", choices=["reject_score", "prob_high", "risk_score"])

    # For visualization parity with your RiMS eval:
    ap.add_argument("--save_embeddings", type=int, default=1)
    return ap.parse_args()


@torch.no_grad()
def run_split(model: SelectiveNet, loader: DataLoader, device: str, save_embeddings: bool):
    model.eval()
    probs_all, y_all, pred_all = [], [], []
    g_all, z_all = [], []
    meta_rows = []
    t0 = time.time()

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        out = model(x, return_parts=True)
        logits = out["logits"]
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)

        probs_all.append(probs.detach().cpu().numpy())
        y_all.append(y.detach().cpu().numpy().astype(int))
        pred_all.append(pred.detach().cpu().numpy().astype(int))
        g_all.append(out["g"].detach().cpu().numpy().astype(np.float32))

        if save_embeddings:
            z_all.append(out["z"].detach().cpu().numpy().astype(np.float32))

        for i in range(len(y)):
            meta_rows.append({
                "id": batch["id"][i],
                "image_path": batch["image_path"][i],
                "DU_grain": batch["DU_grain"][i],
                "time": batch["time"][i],
            })

    probs_all = np.concatenate(probs_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    pred_all = np.concatenate(pred_all, axis=0)
    g_all = np.concatenate(g_all, axis=0)
    z_all = np.concatenate(z_all, axis=0) if (save_embeddings and len(z_all) > 0) else None

    elapsed = time.time() - t0
    return meta_rows, probs_all, y_all, pred_all, g_all, z_all, elapsed


def screening_score(policy: str, probs: np.ndarray, g: np.ndarray) -> np.ndarray:
    if policy == "reject_score":
        return 1.0 - g
    if policy == "prob_high":
        return probs[:, 2]
    if policy == "risk_score":
        return probs_to_risk_score(probs)
    raise ValueError(policy)


def main():
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)

    ckpt_path = args.ckpt_path or os.path.join(args.run_dir, "checkpoints", "best.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = SelectiveNetCfg(**ckpt.get("cfg", {}))
    phy_stats = ckpt.get("phy_stats", None)
    if phy_stats is None:
        p = os.path.join(args.run_dir, "phy_stats.json")
        phy_stats = json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else {"size": (0.0, 1.0), "weight": (0.0, 1.0)}

    df = pd.read_csv(args.csv_path)
    split_col = pick_split_col(df, args.split_col)
    df["_split"] = df[split_col].apply(normalize_split_value)

    for c in ["image_path", "DU_grain"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    if "ID" not in df.columns:
        df["ID"] = df.index.astype(str)
    if "time" not in df.columns:
        df["time"] = ""
    if "size" not in df.columns:
        df["size"] = 0.0
    if "weight" not in df.columns:
        df["weight"] = 0.0

    df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    val_df = df[df["_split"] == "val"].copy()
    test_df = df[df["_split"] == "test"].copy()

    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    # Vision-only baseline: use_physical=False
    ds_val = MaizeRiskDataset(val_df, tfm, args.image_root, phy_stats, use_physical=False)
    ds_test = MaizeRiskDataset(test_df, tfm, args.image_root, phy_stats, use_physical=False)

    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = SelectiveNet(cfg, pretrained=False)
    state = ckpt.get("model", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    model.eval()

    budgets = sorted({float(x) for x in args.budgets.split(",") if x.strip()})
    report_bs = [float(x) for x in args.report_budgets.split(",") if x.strip()]

    def export_one(split_name: str, loader: DataLoader, n_df: int):
        meta_rows, probs, y, y_hat, g, z, elapsed = run_split(model, loader, args.device, bool(args.save_embeddings))

        pred_df = build_predictions_table(
            meta_rows=meta_rows,
            probs=probs,
            y_true=y,
            y_pred=y_hat,
            conflict=None,
            u_proto=None,
            d2_proto=None,
        )
        # add SelectiveNet columns
        pred_df["g"] = g.astype(float)
        pred_df["reject_score"] = (1.0 - g).astype(float)

        pred_df.to_csv(os.path.join(args.run_dir, f"{split_name}_predictions.csv"), index=False)

        # Embedding dump (for any geometry / TSNE / distance visualization later)
        if args.save_embeddings and (z is not None):
            pred_df2 = pred_df.copy()
            pred_df2["row_id"] = np.arange(len(pred_df2), dtype=int)
            pred_df2.to_csv(os.path.join(args.run_dir, f"{split_name}_predictions_with_rowid.csv"), index=False)
            np.save(os.path.join(args.run_dir, f"{split_name}_embeddings.npy"), z.astype(np.float32))

        cm = confusion_matrix(y, y_hat, labels=[0, 1, 2])
        confusion_to_csv(
            cm,
            os.path.join(args.run_dir, f"confusion_matrix_counts_{split_name}.csv"),
            os.path.join(args.run_dir, f"confusion_matrix_normalized_{split_name}.csv"),
        )

        met = f1_metrics(y, y_hat)

        scores = screening_score(args.screen_policy, probs, g)
        curve = make_risk_coverage_curve(scores, y, budgets)
        curve.to_csv(os.path.join(args.run_dir, f"risk_coverage_curve_{split_name}.csv"), index=False)
        aurc = aurc_from_curve(curve)

        recall_at, missed_at = {}, {}
        for b in report_bs:
            idx = (curve["coverage"] - b).abs().idxmin()
            row = curve.loc[idx]
            recall_at[f"recall_high@{int(round(b * 100))}%"] = float(row["recall_high"])
            missed_at[f"missed_high@{int(round(b * 100))}%"] = float(row["missed_high_rate"])

        save_json({
            "baseline": "SelectiveNet",
            "split": split_name,
            "stage1": {
                "backbone": cfg.backbone,
                "ckpt_path": ckpt_path,
                "best_val_macro_f1": float(ckpt.get("best_val_macro_f1", -1.0)),
            },
            "stage2": {
                "fusion": "none (vision-only baseline)",
                "use_physical": False,
                "physical_features": [],
                "risk_head": "3-way softmax (low/medium/high)",
                "selective_mechanism": "selection head g(x) + selective risk + coverage constraint + auxiliary head",
                "target_coverage_train": float(cfg.target_coverage),
                "lambda_cov": float(cfg.lambda_cov),
                "alpha_aux": float(cfg.alpha_aux),
            },
            "screening": {
                "policy": args.screen_policy,
                "interpretation": "reject_score ranks samples for reinspection (higher => more rejected/unreliable)",
            },
            **met,
            "aurc_missed_high": float(aurc),
            "recall_at_budget": recall_at,
            "missed_at_budget": missed_at,
            f"n_{split_name}": int(n_df),
            "avg_time_sec_per_sample": float(elapsed / max(1, len(y))),
        }, os.path.join(args.run_dir, f"{split_name}_summary.json"))

    if args.export_val:
        export_one("val", val_loader, len(val_df))
    export_one("test", test_loader, len(test_df))

    print("[DONE] exported outputs to:", args.run_dir)


if __name__ == "__main__":
    main()
