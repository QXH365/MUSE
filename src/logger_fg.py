"""
自定义日志系统 - 更易读的训练日志
"""
import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


log = logging.getLogger(__name__)


class ReadableLogger(Callback):
    """易读的训练日志记录器"""

    def __init__(self, log_dir: str, stage_name: str = ""):
        super().__init__()
        self.log_dir = log_dir
        self.stage_name = stage_name
        os.makedirs(log_dir, exist_ok=True)

        # 日志文件路径
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.train_log_file = os.path.join(log_dir, f"training_{stage_name}_{timestamp}.log")
        self.metrics_file = os.path.join(log_dir, f"metrics_{stage_name}_{timestamp}.jsonl")

        # 初始化日志文件
        with open(self.train_log_file, "w", encoding="utf-8") as f:
            f.write(f"{'='*80}\n")
            f.write(f"训练日志 - {stage_name}\n")
            f.write(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n\n")

        # 用于累积指标
        self.train_metrics = []
        self.val_metrics = []
        self.epoch_start_time = None

    def on_train_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.epoch_start_time = datetime.now()
        self.train_metrics = []

        msg = f"\n{'─'*80}\n"
        msg += f"Epoch {trainer.current_epoch + 1}/{trainer.max_epochs} - 训练开始\n"
        msg += f"{'─'*80}"
        log.info(msg)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """训练epoch结束 - 输出汇总信息"""
        if not self.train_metrics:
            return

        # 计算平均指标
        avg_metrics = self._average_metrics(self.train_metrics)

        # 计算耗时
        elapsed = (datetime.now() - self.epoch_start_time).total_seconds()

        # 格式化输出
        msg = f"\n[训练] Epoch {trainer.current_epoch + 1} 完成 (耗时: {elapsed:.1f}秒)\n"
        msg += f"  Loss: {avg_metrics.get('train_loss', 0):.4f}\n"
        msg += f"  Micro F1: {avg_metrics.get('train_micro_f1', 0):.4f}\n"
        msg += f"  Macro F1: {avg_metrics.get('train_macro_f1', 0):.4f}\n"
        msg += f"  Subset Accuracy: {avg_metrics.get('train_subset_acc', 0):.4f}\n"

        if 'train_fg_loss' in avg_metrics:
            msg += f"  官能团分类损失: {avg_metrics['train_fg_loss']:.4f}\n"
        if 'train_physics_loss' in avg_metrics:
            msg += f"  物理重建损失:   {avg_metrics['train_physics_loss']:.4f}\n"
        if 'train_comp_rec_loss' in avg_metrics:
            msg += f"  组分重建损失:   {avg_metrics['train_comp_rec_loss']:.4f}\n"
        if 'train_conc_loss' in avg_metrics:
            msg += f"  浓度回归损失:   {avg_metrics['train_conc_loss']:.4f}\n"
        if 'train_disen_loss' in avg_metrics:
            msg += f"  解耦惩罚损失:   {avg_metrics['train_disen_loss']:.4f}\n"

        log.info(msg)

        # 写入日志文件
        with open(self.train_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{msg}\n")

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """验证epoch结束 - 输出详细结果"""
        if not self.val_metrics:
            return

        # 计算平均指标
        avg_metrics = self._average_metrics(self.val_metrics)

        # 格式化输出
        msg = f"\n{'='*80}\n"
        msg += f"[验证] Epoch {trainer.current_epoch + 1} 结果\n"
        msg += f"{'='*80}\n"
        msg += f"  验证损失: {avg_metrics.get('val_loss', 0):.4f}\n"
        msg += f"\n  Micro 指标:\n"
        msg += f"    Precision: {avg_metrics.get('val_micro_precision', 0):.4f}\n"
        msg += f"    Recall:    {avg_metrics.get('val_micro_recall', 0):.4f}\n"
        msg += f"    F1 Score:  {avg_metrics.get('val_micro_f1', 0):.4f}\n"
        msg += f"\n  Macro 指标:\n"
        msg += f"    Precision: {avg_metrics.get('val_macro_precision', 0):.4f}\n"
        msg += f"    Recall:    {avg_metrics.get('val_macro_recall', 0):.4f}\n"
        msg += f"    F1 Score:  {avg_metrics.get('val_macro_f1', 0):.4f} ⭐\n"
        msg += f"\n  Subset Accuracy: {avg_metrics.get('val_subset_acc', 0):.4f}\n"

        if 'val_fg_loss' in avg_metrics:
            msg += f"  官能团分类损失: {avg_metrics['val_fg_loss']:.4f}\n"
        if 'val_physics_loss' in avg_metrics:
            msg += f"  物理重建损失:   {avg_metrics['val_physics_loss']:.4f}\n"
        if 'val_comp_rec_loss' in avg_metrics:
            msg += f"  组分重建损失:   {avg_metrics['val_comp_rec_loss']:.4f}\n"
        if 'val_conc_loss' in avg_metrics:
            msg += f"  浓度回归损失:   {avg_metrics['val_conc_loss']:.4f}\n"

        msg += f"{'='*80}\n"

        log.info(msg)

        # 写入日志文件
        with open(self.train_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{msg}\n")

        # 写入JSONL格式的指标（方便后续分析）
        metrics_record = {
            "epoch": trainer.current_epoch + 1,
            "timestamp": datetime.now().isoformat(),
            "metrics": avg_metrics
        }
        with open(self.metrics_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics_record, ensure_ascii=False) + "\n")

        # 清空累积的指标
        self.val_metrics = []

    def on_train_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule,
        outputs: Any, batch: Any, batch_idx: int
    ) -> None:
        """收集训练batch的指标（不打印）"""
        if outputs is None:
            return

        # 从logged_metrics中提取指标
        metrics = trainer.logged_metrics
        batch_metrics = {k: float(v) for k, v in metrics.items() if k.startswith("train_")}
        if batch_metrics:
            self.train_metrics.append(batch_metrics)

    def on_validation_batch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule,
        outputs: Any, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ) -> None:
        """收集验证batch的指标（不打印）"""
        if outputs is None:
            return

        # 从logged_metrics中提取指标
        metrics = trainer.logged_metrics
        batch_metrics = {k: float(v) for k, v in metrics.items() if k.startswith("val_")}
        if batch_metrics:
            self.val_metrics.append(batch_metrics)

    def _average_metrics(self, metrics_list: list) -> Dict[str, float]:
        """计算指标的平均值"""
        if not metrics_list:
            return {}

        # 收集所有指标的键
        all_keys = set()
        for m in metrics_list:
            all_keys.update(m.keys())

        # 计算每个指标的平均值
        avg = {}
        for key in all_keys:
            values = [m[key] for m in metrics_list if key in m]
            if values:
                avg[key] = sum(values) / len(values)

        return avg

    def on_train_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """训练结束"""
        with open(self.train_log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*80}\n")
            f.write(f"训练结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*80}\n")
