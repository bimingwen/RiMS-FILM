#!/usr/bin/python
# -*- coding: utf-8 -*-
# @Version  : 3.11.9
# @Author   : bimingwen
# @Datetime : 2026/2/11 下午2:52
# @Project  : Maize_CV
# @File     : baseline1_selectivenet_model.py
# baseline1_selectivenet_model.py
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


@dataclass
class SelectiveNetCfg:
    backbone: str = "swin_tiny_patch4_window7_224"
    num_classes: int = 3
    dropout: float = 0.1

    # SelectiveNet objective
    target_coverage: float = 0.20   # desired accept rate during training
    lambda_cov: float = 32.0        # penalty weight for (mean(g)-c)^2
    alpha_aux: float = 0.5          # aux CE weight (stabilizer)


class SelectiveNet(nn.Module):
    """
    SelectiveNet-style model:
      - f(x): classifier logits (selected prediction head)
      - g(x): selection probability in (0,1) (accept / not reject)
      - h(x): auxiliary logits trained on all samples
    """
    def __init__(self, cfg: SelectiveNetCfg, pretrained: bool = True):
        super().__init__()
        self.cfg = cfg

        self.backbone = timm.create_model(
            cfg.backbone, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        feat_dim = int(getattr(self.backbone, "num_features", 768))

        self.norm = nn.LayerNorm(feat_dim)

        self.pred_head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, cfg.num_classes),
        )
        self.aux_head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, cfg.num_classes),
        )
        self.sel_head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, image: torch.Tensor, return_parts: bool = False):
        z = self.backbone(image)
        if z.dim() != 2:
            z = z.view(z.size(0), -1)
        z = self.norm(z)

        logits = self.pred_head(z)              # f(x)
        logits_aux = self.aux_head(z)           # h(x)
        g_logit = self.sel_head(z).squeeze(1)   # selection logit
        g = torch.sigmoid(g_logit)              # g(x) in (0,1)

        if return_parts:
            return {"logits": logits, "logits_aux": logits_aux, "g": g, "z": z}

        return logits, g, logits_aux


def selective_loss(
    logits: torch.Tensor,
    logits_aux: torch.Tensor,
    g: torch.Tensor,
    y: torch.Tensor,
    target_cov: float,
    lambda_cov: float,
    alpha_aux: float,
    label_smoothing: float = 0.0,
):
    """
    Original SelectiveNet flavor:
      selective risk: E[g * CE] / E[g]
      coverage penalty: (mean(g) - c)^2
      auxiliary CE: CE(h(x), y)

    NOTE: This baseline is *not* designed for "high-risk-first",
          but for "reject unreliable samples". Screening uses reject_score=1-g.
    """
    ce = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)  # [B]
    g_mean = g.mean().clamp_min(1e-6)
    sel_risk = (g * ce).sum() / (g_mean * len(y))

    cov_pen = (g_mean - float(target_cov)) ** 2

    aux_ce = F.cross_entropy(logits_aux, y, label_smoothing=label_smoothing)

    total = sel_risk + float(lambda_cov) * cov_pen + float(alpha_aux) * aux_ce
    return total, sel_risk.detach(), g_mean.detach(), cov_pen.detach(), aux_ce.detach()
