#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午3:32
# @Project  : Maize_CV
# @File     : baseline2_td_eval.py
# baseline2_td_eval_full.py
from __future__ import annotations
import argparse, os, glob
import numpy as np
import pandas as pd
import torch
import timm
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import confusion_matrix

from rims_utils import (
    pick_split_col, normalize_split_value, map_du_to_risk,
    build_predictions_table, make_risk_coverage_curve,
    aurc_from_curve, save_json, MaizeRiskDataset,
    f1_metrics, confusion_to_csv
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_path", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--image_root", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    # budgets for curve (建议与你 RiMS 的 budgets 保持一致)
    ap.add_argument("--budgets", default="0,0.01,0.02,0.03,0.04,0.05,0.06,0.07,0.08,0.09,0.10,0.12,0.15,0.18,0.20,0.25,0.30")

    # budgets to report in summary (Top-B% metrics)
    ap.add_argument("--report_budgets", default="0.05,0.10,0.20,0.30")

    # backbone must match training
    ap.add_argument("--backbone", default="swin_tiny_patch4_window7_224")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    return ap.parse_args()


@torch.no_grad()
def predict_probs_and_pred(model, loader, device):
    model.eval()
    probs, preds, ys = [], [], []
    meta = []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        logits = model(x)
        p = torch.softmax(logits, dim=1)
        pred = p.argmax(dim=1)

        probs.append(p.cpu().numpy())
        preds.append(pred.cpu().numpy())
        ys.append(y.cpu().numpy())

        # keep meta rows aligned with dataset order
        for i in range(len(y)):
            meta.append({
                "id": batch["id"][i],
                "image_path": batch["image_path"][i],
                "DU_grain": batch["DU_grain"][i],
                "time": batch["time"][i],
            })

    probs = np.concatenate(probs, axis=0)
    preds = np.concatenate(preds, axis=0).astype(int)
    ys = np.concatenate(ys, axis=0).astype(int)
    return meta, probs, preds, ys


def main():
    args = parse_args()
    os.makedirs(args.run_dir, exist_ok=True)

    ckpt_dir = os.path.join(args.run_dir, "checkpoints")
    if not os.path.exists(ckpt_dir):
        raise RuntimeError(f"Missing checkpoints folder: {ckpt_dir}")

    dyn_ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")))
    if len(dyn_ckpts) == 0:
        raise RuntimeError(f"No epoch_*.pt found under {ckpt_dir}. Did you train with --save_every?")

    best_ckpt = os.path.join(ckpt_dir, "best.pt")
    if not os.path.exists(best_ckpt):
        raise RuntimeError(f"Missing best.pt under {ckpt_dir}")

    print(f"[TD] found {len(dyn_ckpts)} dynamic checkpoints")

    # load split csv
    df = pd.read_csv(args.csv_path)
    split_col = pick_split_col(df, "auto")
    df["_split"] = df[split_col].apply(normalize_split_value)
    df["risk_y"] = df["DU_grain"].apply(map_du_to_risk).astype(int)

    test_df = df[df["_split"] == "test"].copy()
    if len(test_df) == 0:
        raise RuntimeError("Empty test split. Check your split column values.")
    print("[TD] test samples:", len(test_df))

    # dataset
    tfm = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406),
                             std=(0.229, 0.224, 0.225)),
    ])
    ds_test = MaizeRiskDataset(test_df, tfm, args.image_root, phy_stats={}, use_physical=False)
    loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    # final model (best.pt)
    model_final = timm.create_model(args.backbone, pretrained=False, num_classes=3)
    model_final.load_state_dict(torch.load(best_ckpt, map_location=args.device))
    model_final.to(args.device)

    meta_rows, probs_final, pred_final, y_true = predict_probs_and_pred(model_final, loader, args.device)

    # training-dynamics instability score: disagreement with final prediction across checkpoints
    disagreement = np.zeros(len(y_true), dtype=float)
    for ck in dyn_ckpts:
        m = timm.create_model(args.backbone, pretrained=False, num_classes=3)
        m.load_state_dict(torch.load(ck, map_location=args.device))
        m.to(args.device)
        _, _, pred_k, _ = predict_probs_and_pred(m, loader, args.device)
        disagreement += (pred_k != pred_final).astype(float)

    instability = disagreement / float(len(dyn_ckpts))  # in [0,1]

    # 1) predictions table (RiMS-compatible columns)
    pred_df = build_predictions_table(
        meta_rows=meta_rows,
        probs=probs_final,
        y_true=y_true,
        y_pred=pred_final,
        conflict=None,
        u_proto=None,
        d2_proto=None,
    )
    pred_df["instability"] = instability.astype(float)
    pred_df.to_csv(os.path.join(args.run_dir, "test_predictions.csv"), index=False)

    # 2) confusion matrix exports (optional but good for parity)
    cm = confusion_matrix(y_true, pred_final, labels=[0, 1, 2])
    confusion_to_csv(
        cm,
        os.path.join(args.run_dir, "confusion_matrix_counts_test.csv"),
        os.path.join(args.run_dir, "confusion_matrix_normalized_test.csv"),
    )

    # 3) classification metrics
    met = f1_metrics(y_true, pred_final)  # should contain macro_f1/micro_f1 etc.

    # 4) fixed-budget curve & AURC using instability as screening score
    budgets = sorted({float(x) for x in args.budgets.split(",") if x.strip()})
    curve = make_risk_coverage_curve(instability, y_true, budgets)
    curve.to_csv(os.path.join(args.run_dir, "risk_coverage_curve_test.csv"), index=False)
    aurc = aurc_from_curve(curve)

    # 5) Top-B report fields consistent with your summary
    report_bs = [float(x) for x in args.report_budgets.split(",") if x.strip()]
    recall_at, missed_at = {}, {}
    for b in report_bs:
        idx = (curve["coverage"] - b).abs().idxmin()
        row = curve.loc[idx]
        recall_at[f"recall_high@{int(round(b * 100))}%"] = float(row["recall_high"])
        missed_at[f"missed_high@{int(round(b * 100))}%"] = float(row["missed_high_rate"])

    # 6) summary.json aligned with your comparison pipeline
    save_json({
        "baseline": "TrainingDynamicsSelective",
        "split": "test",
        "stage1": {
            "backbone": args.backbone,
            "ckpt_path": best_ckpt,
            "n_dyn_ckpts": int(len(dyn_ckpts)),
        },
        "screening": {
            "policy": "instability (disagreement ratio vs final model across checkpoints)",
            "note": "higher instability => higher priority for reinspection (Top-B)",
        },
        **met,
        "aurc_missed_high": float(aurc),
        "recall_at_budget": recall_at,
        "missed_at_budget": missed_at,
        "n_test": int(len(y_true)),
    }, os.path.join(args.run_dir, "test_summary.json"))

    print("[DONE] TD baseline exported:")
    print(" - test_predictions.csv")
    print(" - confusion_matrix_counts_test.csv / confusion_matrix_normalized_test.csv")
    print(" - risk_coverage_curve_test.csv")
    print(" - test_summary.json")


if __name__ == "__main__":
    main()
