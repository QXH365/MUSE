"""
MixtureFGTrainer — PyTorch Lightning 训练器

损失组成：
  1. L_fg       — 匈牙利匹配 BCE（官能团分类，支持浓度软标签）
  2. L_physics  — Beer-Lambert 物理重建（x̂ = Σ ĉ·ŝ ≈ x）
  3. L_comp_rec — 各组分纯光谱重建（L1，与官能团匹配同排列）
  4. L_conc     — 浓度回归（MSE，softmax 输出 vs GT）
  5. L_disen    — 表征解耦协方差惩罚（z_struct ⊥ z_conc）

匈牙利匹配：多目标代价矩阵（FG-BCE + 浓度匹配），K=2 全 GPU 向量化解析解。
"""

import inspect
import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from model_fg import MixtureFGConfig, MixtureFGModel, MultiLabelOutput
from utils import compute_hungarian_assignment


# ──────────────────────────────────────────────
# Focal Loss
# ──────────────────────────────────────────────

class FocalBCELoss(nn.Module):
    """
    多标签 Focal Loss（逐标签独立计算）。
    gamma=0 时退化为普通 BCEWithLogitsLoss。
    可与 pos_weight 组合使用（处理长尾类别不平衡）。
    """
    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma      = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_weight
        )
        probs = torch.sigmoid(logits)
        p_t   = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - p_t).pow(self.gamma)
        return (focal_weight * bce).mean()

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# 指标计算
# ──────────────────────────────────────────────

def _multilabel_micro_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> Dict[str, torch.Tensor]:
    """
    计算多标签分类的 micro / macro / subset_acc 指标。
    支持 [B, G] 或 [B*K, G] 形状（展平后统一计算）。
    """
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).to(labels.dtype)

    # Micro（全局汇总）
    tp = (preds * labels).sum()
    fp = (preds * (1.0 - labels)).sum()
    fn = ((1.0 - preds) * labels).sum()

    micro_precision = tp / (tp + fp + eps)
    micro_recall    = tp / (tp + fn + eps)
    micro_f1 = 2 * micro_precision * micro_recall / (micro_precision + micro_recall + eps)

    # Macro（逐标签平均）
    tp_l = (preds * labels).sum(dim=0)
    fp_l = (preds * (1.0 - labels)).sum(dim=0)
    fn_l = ((1.0 - preds) * labels).sum(dim=0)

    prec_l = tp_l / (tp_l + fp_l + eps)
    rec_l  = tp_l / (tp_l + fn_l + eps)
    f1_l   = 2 * prec_l * rec_l / (prec_l + rec_l + eps)

    macro_precision = prec_l.mean()
    macro_recall    = rec_l.mean()
    macro_f1        = f1_l.mean()

    exact_match = (preds == labels).all(dim=1).float().mean()

    return {
        "micro_precision": micro_precision,
        "micro_recall":    micro_recall,
        "micro_f1":        micro_f1,
        "macro_precision": macro_precision,
        "macro_recall":    macro_recall,
        "macro_f1":        macro_f1,
        "subset_acc":      exact_match,
    }


# ──────────────────────────────────────────────
# 训练器
# ──────────────────────────────────────────────

class MixtureFGTrainer(pl.LightningModule):
    def __init__(
        self,
        config: MixtureFGConfig,
        lr: float = 1e-3,
        total_steps: int = 1000,
        warmup_ratio: float = 0.1,
        threshold: float = 0.5,
        # 损失权重
        physics_lambda: float = 0.2,
        component_recon_lambda: float = 0.1,
        conc_reg_lambda: float = 0.05,
        disentangle_lambda: float = 0.01,
        disentangle_warmup_epochs: int = 2,
        # 软标签（修复：真正修改标签目标，而非只改样本权重）
        soft_label_enabled: bool = False,
        soft_label_gamma: float = 0.5,
        soft_label_min_conf: float = 0.1,
        # 匈牙利匹配：浓度项权重（相对于 FG-BCE 的比例）
        conc_match_w: float = 0.3,
        # Focal Loss
        use_focal_loss: bool = False,
        focal_gamma: float = 2.0,
        # OT-CFM
        use_cfm: bool = False,
        cfm_lambda: float = 1.0,
        cfm_ramp_epochs: int = 3,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["config"])
        self.model = MixtureFGModel(config)

        self.lr = lr
        self.total_steps = total_steps
        self.warmup_ratio = warmup_ratio
        self.threshold = threshold

        self.physics_lambda = physics_lambda
        self.component_recon_lambda = component_recon_lambda
        self.conc_reg_lambda = conc_reg_lambda
        self.disentangle_lambda = disentangle_lambda
        self.disentangle_warmup_epochs = disentangle_warmup_epochs

        self.soft_label_enabled = soft_label_enabled
        self.soft_label_gamma = soft_label_gamma
        self.soft_label_min_conf = soft_label_min_conf
        self.conc_match_w = conc_match_w
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.use_cfm = use_cfm
        self.cfm_lambda = cfm_lambda
        self.cfm_ramp_epochs = cfm_ramp_epochs

        self._train_losses: List[float] = []
        self._val_losses: List[float] = []

        # FocalBCELoss 只在此处实例化一次，避免每个训练 step 重复构造
        if self.use_focal_loss:
            self._focal_loss_fn: Optional[FocalBCELoss] = FocalBCELoss(
                gamma=self.focal_gamma,
                pos_weight=self.model.pos_weight,
            )
        else:
            self._focal_loss_fn = None

    # ── 工具方法 ──────────────────────────────────

    @property
    def _pos_weight(self) -> Optional[torch.Tensor]:
        return self.model.pos_weight

    @property
    def _n_components(self) -> int:
        return self.model.config.n_components

    def _make_soft_labels(
        self,
        fg_labels: torch.Tensor,    # [B, K, G]  硬标签
        conc_gt: torch.Tensor,      # [B, K]      各组分浓度
    ) -> torch.Tensor:
        """
        修复：真正实现 p.md Proposal 3 的软标签。
        ỹ_g = y_g · c^gamma（正标签按浓度置信度软化）
        负标签保持为 0，不受影响。
        """
        gamma = self.soft_label_gamma
        min_conf = self.soft_label_min_conf

        # 浓度置信因子：c_k^gamma，夹紧在 [min_conf, 1]
        conc_factor = conc_gt.unsqueeze(-1)  # [B, K, 1]
        soft_pos = (conc_factor ** gamma).clamp(min=min_conf, max=1.0)  # [B, K, 1]

        # 只软化正标签，负标签为 0
        soft_labels = torch.where(
            fg_labels > 0.5,
            soft_pos.expand_as(fg_labels),
            torch.zeros_like(fg_labels),
        )
        return soft_labels

    def _compute_optimal_permutation(
        self,
        logits: torch.Tensor,      # [B, K, G]  已 detach
        fg_targets: torch.Tensor,  # [B, K, G]  硬标签
        conc_pred: torch.Tensor,   # [B, K]     已 detach
        conc_gt: torch.Tensor,     # [B, K]
    ) -> torch.Tensor:              # [B, K] long — perm[b, k] = 最优目标索引
        """
        多目标匈牙利匹配：代价 = FG-BCE + conc_match_w * |conc_pred - conc_gt|

        设计动机：纯 FG-BCE 在组分 FG 相似时代价矩阵近乎对称，匹配退化为随机；
        加入浓度匹配项后，"强槽→高浓度 GT、弱槽→低浓度 GT"这一物理先验被显式编码，
        防止错配引发反向梯度冲毁 comp_rec_loss 和 conc_loss。

        K=2：解析解，全 GPU 向量化，无 scipy、无 Python 循环。
        K>2：回退至 scipy（构造含浓度项的完整代价矩阵）。
        """
        B, K, G = logits.shape

        with torch.no_grad():
            if K == 2:
                # ── FG BCE 代价（全部 4 个槽-目标组合）──────────────
                def _bce(pred_slot: int, tgt_slot: int) -> torch.Tensor:
                    return F.binary_cross_entropy_with_logits(
                        logits[:, pred_slot],
                        fg_targets[:, tgt_slot].float(),
                        reduction="none",
                    ).mean(-1)   # [B]

                c00, c01 = _bce(0, 0), _bce(0, 1)
                c10, c11 = _bce(1, 0), _bce(1, 1)

                # ── 浓度匹配代价（L1，值域 [0,1]，与 BCE 量级相近）──
                w = self.conc_match_w
                cc00 = (conc_pred[:, 0] - conc_gt[:, 0]).abs()
                cc01 = (conc_pred[:, 0] - conc_gt[:, 1]).abs()
                cc10 = (conc_pred[:, 1] - conc_gt[:, 0]).abs()
                cc11 = (conc_pred[:, 1] - conc_gt[:, 1]).abs()

                # ── 比较两种全局最优排列 ─────────────────────────────
                cost_straight = (c00 + w * cc00) + (c11 + w * cc11)
                cost_swap     = (c01 + w * cc01) + (c10 + w * cc10)

                swap = cost_swap < cost_straight          # [B] bool
                # perm[b] = [1,0] if swap else [0,1]
                return torch.stack([swap.long(), (~swap).long()], dim=1)

            else:
                # ── K>2：构建完整 [B, K, K] 代价矩阵 ─────────────────
                cost = torch.zeros(B, K, K, device=logits.device)
                w = self.conc_match_w
                for i in range(K):
                    for j in range(K):
                        fg_c = F.binary_cross_entropy_with_logits(
                            logits[:, i],
                            fg_targets[:, j].float(),
                            reduction="none",
                        ).mean(-1)
                        cc = (conc_pred[:, i] - conc_gt[:, j]).abs()
                        cost[:, i, j] = fg_c + w * cc

                assignments = compute_hungarian_assignment(cost)
                perm = torch.zeros(B, K, dtype=torch.long, device=logits.device)
                for b, (_, ci) in enumerate(assignments):
                    perm[b] = torch.tensor(ci, dtype=torch.long, device=logits.device)
                return perm

    @staticmethod
    def _gather_by_perm(tensor: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
        """
        按排列索引 perm[B, K] 对 tensor[B, K, ...] 的 K 维重排。
        完全在 GPU 上运行，无 Python 循环。

        tensor: [B, K] 或 [B, K, D]
        perm  : [B, K] long
        """
        if tensor.dim() == 2:    # [B, K]
            return torch.gather(tensor, 1, perm)
        elif tensor.dim() == 3:  # [B, K, D]
            return torch.gather(tensor, 1, perm.unsqueeze(-1).expand_as(tensor))
        else:
            raise ValueError(f"_gather_by_perm: 不支持 {tensor.dim()} 维 tensor")

    def _fg_loss(
        self,
        logits: torch.Tensor,          # [B, K, G]（已按匈牙利排列）
        matched_targets: torch.Tensor, # [B, K, G]
    ) -> torch.Tensor:
        B, K, G = logits.shape
        flat_logits  = logits.reshape(-1, G)
        flat_targets = matched_targets.reshape(-1, G)
        if self.use_focal_loss and self._focal_loss_fn is not None:
            # pos_weight 在 __init__ 时捕获自 CPU；每次调用前同步到当前设备
            self._focal_loss_fn.pos_weight = self._pos_weight
            return self._focal_loss_fn(flat_logits, flat_targets)
        loss_fn = (
            nn.BCEWithLogitsLoss(pos_weight=self._pos_weight)
            if self._pos_weight is not None
            else nn.BCEWithLogitsLoss()
        )
        return loss_fn(flat_logits, flat_targets)

    def _component_recon_loss(
        self,
        spectra_pred: torch.Tensor,    # [B, K, L]（模型输出）
        matched_ir_comp: torch.Tensor, # [B, K, L]（已排列的真值）
    ) -> torch.Tensor:
        """各组分纯光谱重建损失（L1 对光谱噪声更鲁棒）。"""
        return F.l1_loss(spectra_pred, matched_ir_comp)

    def _disentangle_loss(
        self,
        z_struct: torch.Tensor,  # [B, K, d_half]
        z_conc: torch.Tensor,    # [B, K, d_half]
    ) -> torch.Tensor:
        """
        修复：在真正的分裂向量（非同一向量的两个投影）上计算协方差惩罚。
        展平 K 维后计算跨批次的结构-浓度协方差矩阵 Frobenius 范数。
        """
        if self.current_epoch < self.disentangle_warmup_epochs:
            return torch.zeros(1, device=z_struct.device).squeeze()

        N = z_struct.shape[0] * z_struct.shape[1]
        if N <= 1:
            return torch.zeros(1, device=z_struct.device).squeeze()

        zs = z_struct.reshape(N, -1)  # [N, d_half]
        zc = z_conc.reshape(N, -1)    # [N, d_half]

        zs = zs - zs.mean(0, keepdim=True)
        zc = zc - zc.mean(0, keepdim=True)

        cov = (zs.T @ zc) / (N - 1)   # [d_half, d_half]
        return (cov ** 2).sum()

    # ── Lightning 接口 ────────────────────────────

    def forward(self, batch):
        return self.model(**batch)

    def training_step(self, batch, batch_idx):
        fg_labels       = batch["fg_labels"]          # [B, K, G]  硬标签
        ir_components   = batch["ir_components"]      # [B, K, L]
        conc_gt         = batch["concentrations_gt"]  # [B, K]

        # 前向推断（不传 fg_labels 等监督信号，模型只返回预测）
        out: MultiLabelOutput = self.model(
            encoder_input=batch["encoder_input"],
            encoder_pad_mask=batch.get("encoder_pad_mask"),
        )

        # ── 步骤 1：多目标匈牙利匹配（FG-BCE + 浓度匹配，K=2 解析解）──
        perm = self._compute_optimal_permutation(
            out.logits.detach(), fg_labels,
            out.conc_pred.detach(), conc_gt,
        )   # [B, K]

        # ── 步骤 2：按最优排列重排目标 ──
        matched_fg_hard = self._gather_by_perm(fg_labels,    perm)   # [B, K, G]
        matched_ir_comp = self._gather_by_perm(ir_components, perm)  # [B, K, L]
        matched_conc    = self._gather_by_perm(conc_gt,       perm)  # [B, K]

        # ── 步骤 3：软标签（修复：真正修改目标值） ──
        if self.soft_label_enabled:
            matched_fg_for_loss = self._make_soft_labels(matched_fg_hard, matched_conc)
        else:
            matched_fg_for_loss = matched_fg_hard

        # ── 步骤 4：各项损失 ──
        fg_loss       = self._fg_loss(out.logits, matched_fg_for_loss)
        comp_rec_loss = self._component_recon_loss(out.spectra_pred, matched_ir_comp)
        conc_loss     = F.mse_loss(out.conc_pred, matched_conc)
        disen_loss    = self._disentangle_loss(out.z_struct, out.z_conc)

        total = (
            fg_loss
            + self.component_recon_lambda * comp_rec_loss
            + self.conc_reg_lambda        * conc_loss
            + self.disentangle_lambda     * disen_loss
        )

        # ── OT-CFM 损失（渐进权重：前 cfm_ramp_epochs 轮线性增大）──
        if self.use_cfm and self.model.vf_net is not None:
            B = out.z_conc.shape[0]
            t_sample  = torch.rand(B, device=out.z_conc.device)
            cfm_loss, _ = self.model.compute_cfm_loss(
                z_conc=out.z_conc,
                x_mix=batch["encoder_input"]["IR"],
                matched_ir_comp=matched_ir_comp,
                t=t_sample,
            )
            ramp       = min(float(self.current_epoch) / max(self.cfm_ramp_epochs, 1), 1.0)
            lambda_cfm = self.cfm_lambda * ramp
            total      = total + lambda_cfm * cfm_loss
        else:
            cfm_loss   = torch.zeros(1, device=total.device).squeeze()
            lambda_cfm = 0.0

        # ── 日志 ──
        self._train_losses.append(float(total.detach()))

        log_kwargs = dict(prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)
        self.log("train_loss",          total,        prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        self.log("train_fg_loss",       fg_loss,      **log_kwargs)
        self.log("train_comp_rec_loss", comp_rec_loss, **log_kwargs)
        self.log("train_conc_loss",     conc_loss,    **log_kwargs)
        self.log("train_disen_loss",    disen_loss,   **log_kwargs)
        self.log("train_cfm_loss",      cfm_loss,     **log_kwargs)
        self.log("lambda_cfm",          lambda_cfm,   **log_kwargs)

        # 指标（使用硬标签，展平 K 维度）
        B, K, G = out.logits.shape
        flat_logits = out.logits.detach().reshape(B * K, G)
        flat_labels = matched_fg_hard.reshape(B * K, G)
        metrics = _multilabel_micro_metrics(flat_logits, flat_labels, self.threshold)
        self.log("train_micro_f1",   metrics["micro_f1"],   prog_bar=True,  on_step=True,  on_epoch=True, sync_dist=True)
        self.log("train_macro_f1",   metrics["macro_f1"],   prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)
        self.log("train_subset_acc", metrics["subset_acc"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)

        opt = self.optimizers()
        if opt is not None:
            self.log("lr", opt.param_groups[0]["lr"], prog_bar=True, on_step=True, on_epoch=False)

        return total

    def validation_step(self, batch, batch_idx=0):
        fg_labels     = batch["fg_labels"]          # [B, K, G]
        ir_components = batch["ir_components"]      # [B, K, L]
        conc_gt       = batch["concentrations_gt"]  # [B, K]

        out: MultiLabelOutput = self.model(
            encoder_input=batch["encoder_input"],
            encoder_pad_mask=batch.get("encoder_pad_mask"),
        )

        # 验证也需要匈牙利匹配才能正确评估（多目标，与训练一致）
        perm = self._compute_optimal_permutation(
            out.logits.detach(), fg_labels,
            out.conc_pred.detach(), conc_gt,
        )   # [B, K]

        matched_fg_hard = self._gather_by_perm(fg_labels,    perm)
        matched_ir_comp = self._gather_by_perm(ir_components, perm)
        matched_conc    = self._gather_by_perm(conc_gt,       perm)

        fg_loss       = self._fg_loss(out.logits, matched_fg_hard)
        comp_rec_loss = self._component_recon_loss(out.spectra_pred, matched_ir_comp)
        conc_loss     = F.mse_loss(out.conc_pred, matched_conc)

        total = (
            fg_loss
            + self.component_recon_lambda * comp_rec_loss
            + self.conc_reg_lambda        * conc_loss
        )

        # 验证时也计算 CFM loss（不带 ramp，用于监控）
        if self.use_cfm and self.model.vf_net is not None:
            B = out.z_conc.shape[0]
            t_sample  = torch.rand(B, device=out.z_conc.device)
            cfm_loss, _ = self.model.compute_cfm_loss(
                z_conc=out.z_conc,
                x_mix=batch["encoder_input"]["IR"],
                matched_ir_comp=matched_ir_comp,
                t=t_sample,
            )
            total = total + self.cfm_lambda * cfm_loss
        else:
            cfm_loss = torch.zeros(1, device=total.device).squeeze()

        if total is not None:
            self._val_losses.append(float(total.detach()))

        log_kwargs = dict(prog_bar=False, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_loss",          total,        prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_fg_loss",       fg_loss,      **log_kwargs)
        self.log("val_comp_rec_loss", comp_rec_loss, **log_kwargs)
        self.log("val_conc_loss",     conc_loss,    **log_kwargs)
        self.log("val_cfm_loss",      cfm_loss,     **log_kwargs)

        B, K, G = out.logits.shape
        flat_logits = out.logits.reshape(B * K, G)
        flat_labels = matched_fg_hard.reshape(B * K, G)
        metrics = _multilabel_micro_metrics(flat_logits, flat_labels, self.threshold)

        self.log("val_micro_precision", metrics["micro_precision"], **log_kwargs)
        self.log("val_micro_recall",    metrics["micro_recall"],    **log_kwargs)
        self.log("val_micro_f1",        metrics["micro_f1"],    prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_macro_precision", metrics["macro_precision"], **log_kwargs)
        self.log("val_macro_recall",    metrics["macro_recall"],    **log_kwargs)
        self.log("val_macro_f1",        metrics["macro_f1"],    prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        self.log("val_subset_acc",      metrics["subset_acc"],  prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)

        return total

    def on_train_epoch_end(self):
        self._train_losses.clear()

    def on_validation_epoch_end(self):
        self._val_losses.clear()

    def configure_optimizers(self):
        fused_supported = "fused" in inspect.signature(AdamW).parameters
        use_fused = fused_supported and torch.cuda.is_available()
        opt_kwargs = {"lr": self.lr, "weight_decay": 0.01}
        if use_fused:
            opt_kwargs["fused"] = True
        optimizer = AdamW(self.parameters(), **opt_kwargs)

        warmup_steps = int(self.total_steps * self.warmup_ratio)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, self.total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
