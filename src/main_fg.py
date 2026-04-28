import argparse
import glob
import inspect
import logging
import math
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint, RichProgressBar
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from data_fg import (
    MixtureFGDataCollator,
    MixtureFGIterableDataset,
    infer_smiles_and_fg_cols,
)
from logger_fg import ReadableLogger
from model_fg import MixtureFGConfig
from trainer_fg import MixtureFGTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        log.warning("Config file not found: %s (CLI/default values only)", config_path)
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def find_parquet_files(data_path: str) -> List[str]:
    files = sorted(
        glob.glob(os.path.join(data_path, "**", "*.parquet"), recursive=True)
        or glob.glob(os.path.join(data_path, "*.parquet"))
    )
    if not files:
        raise FileNotFoundError(f"No parquet files found under: {data_path}")
    return files


def get_parquet_columns(parquet_file: str) -> List[str]:
    try:
        import pyarrow.parquet as pq
        return list(pq.read_schema(parquet_file).names)
    except Exception:
        return list(pd.read_parquet(parquet_file).columns)


def assert_required_column_in_all_files(parquet_files: List[str], required_col: str) -> None:
    missing: List[str] = []
    for fp in parquet_files:
        cols = get_parquet_columns(fp)
        if required_col not in cols:
            missing.append(fp)
    if missing:
        first = missing[0]
        first_cols = get_parquet_columns(first)
        raise ValueError(
            f"Required column '{required_col}' is missing in {len(missing)} file(s). "
            f"First missing file: {first}\n"
            f"Columns in first missing file: {first_cols[:40]}{' ...' if len(first_cols) > 40 else ''}"
        )


def common_columns(parquet_files: List[str], max_files: int = 64) -> set:
    cols_intersection: Optional[set] = None
    for fp in parquet_files[:max_files]:
        cols = set(get_parquet_columns(fp))
        cols_intersection = cols if cols_intersection is None else (cols_intersection & cols)
        if not cols_intersection:
            break
    return cols_intersection or set()


def filter_binary_columns(parquet_file: str, columns: List[str], max_rows: int = 200000) -> List[str]:
    if not columns:
        return []
    df = pd.read_parquet(parquet_file, columns=columns)
    if len(df) > max_rows:
        df = df.iloc[:max_rows]

    keep: List[str] = []
    for col in columns:
        s = df[col]
        non_null = s.dropna()
        if non_null.empty:
            continue
        sample = non_null.head(1024)
        if not bool(sample.map(np.isscalar).all()):
            continue
        if pd.api.types.is_bool_dtype(s):
            keep.append(col)
            continue
        numeric = pd.to_numeric(s, errors="coerce")
        nn_mask = s.notna()
        if nn_mask.any() and not numeric[nn_mask].notna().all():
            continue
        unique_vals = set(numeric[nn_mask].astype(np.float32).unique().tolist())
        if unique_vals.issubset({0.0, 1.0}):
            keep.append(col)
    return keep


def parse_csv_list(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return vals if vals else None


def parse_int_list(raw: Optional[str], default: List[int]) -> List[int]:
    if raw is None:
        return default
    vals = [x.strip() for x in raw.split(",") if x.strip()]
    return [int(x) for x in vals] if vals else default


def parse_devices(raw):
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.isdigit():
            return int(s)
        return s
    return raw


def estimate_pos_weight(parquet_file: str, fg_cols: List[str], max_rows: int = 200000) -> List[float]:
    """pos_weight = neg / pos，用于 BCEWithLogitsLoss 的类别不平衡修正。"""
    df = pd.read_parquet(parquet_file, columns=fg_cols)
    if len(df) > max_rows:
        df = df.iloc[:max_rows]
    y = df.fillna(0).astype(np.float32).to_numpy(copy=True)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    w = neg / np.clip(pos, 1.0, None)
    w = np.clip(w, 1.0, max_rows)
    return w.tolist()


def main():
    parser = argparse.ArgumentParser(description="Mixture IR -> Functional Group Multi-label Training")
    parser.add_argument("--config", type=str, default="config_fg.yaml")
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--n_compounds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--train_samples", type=int, default=None,
                        help="混合物事件数（每事件包含 n_compounds 个组分信息）")
    parser.add_argument("--val_samples", type=int, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--ir_col", type=str, default=None)
    parser.add_argument("--smiles_col", type=str, default=None)
    parser.add_argument("--formula_col", type=str, default=None)
    parser.add_argument("--fg_cols", type=str, default=None, help="Comma-separated functional group columns.")

    parser.add_argument("--spectrum_length", type=int, default=None)
    parser.add_argument("--normalize_mixture", type=int, default=None)
    parser.add_argument("--use_formula", type=int, default=None)
    parser.add_argument("--formula_tokenizer_path", type=str, default=None)
    parser.add_argument("--max_formula_length", type=int, default=None)

    # 模型架构
    parser.add_argument("--d_model", type=int, default=None)
    parser.add_argument("--encoder_layers", type=int, default=None)
    parser.add_argument("--slot_decoder_layers", type=int, default=None)
    parser.add_argument("--encoder_attention_heads", type=int, default=None)
    parser.add_argument("--encoder_ffn_dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--activation_function", type=str, default=None)

    # 损失权重
    parser.add_argument("--physics_lambda", type=float, default=None)
    parser.add_argument("--component_recon_lambda", type=float, default=None)
    parser.add_argument("--conc_reg_lambda", type=float, default=None)
    parser.add_argument("--disentangle_lambda", type=float, default=None)
    parser.add_argument("--disentangle_warmup_epochs", type=int, default=None)

    # 软标签
    parser.add_argument("--soft_label_enabled", type=int, default=None)
    parser.add_argument("--soft_label_gamma", type=float, default=None)
    parser.add_argument("--soft_label_min_conf", type=float, default=None)

    # 训练控制
    parser.add_argument("--auto_pos_weight", type=int, default=None)
    parser.add_argument("--pos_weight_max", type=float, default=None)
    parser.add_argument("--curriculum_training", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--gradient_clip_val", type=float, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=None)
    parser.add_argument("--early_stopping_patience", type=int, default=None)
    parser.add_argument("--monitor_metric", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--prefetch_factor", type=int, default=None)
    parser.add_argument("--precision", type=str, default=None)
    parser.add_argument("--accelerator", type=str, default=None)
    parser.add_argument("--devices", type=str, default=None)
    parser.add_argument("--strategy", type=str, default=None)

    cli = parser.parse_args()
    cfg = load_config(cli.config)

    def get(key: str, default):
        cli_val = getattr(cli, key, None)
        if cli_val is not None:
            return cli_val
        return cfg.get(key, default)

    data_path              = get("data_path", None)
    output_dir             = get("output_dir", "results_mixture_fg")
    n_compounds            = int(get("n_compounds", 2))
    epochs                 = int(get("epochs", 12))
    batch_size             = int(get("batch_size", 512))
    lr                     = float(get("lr", 1e-3))
    train_samples          = int(get("train_samples", 5_000_000))
    val_samples            = int(get("val_samples", 5_000))
    val_ratio              = float(get("val_ratio", 0.1))
    seed                   = int(get("seed", 42))

    ir_col                 = get("ir_col", "ir_spectra")
    smiles_col             = get("smiles_col", None)
    formula_col            = get("formula_col", "molecular_formula")
    fg_cols_arg            = parse_csv_list(get("fg_cols", None))

    spectrum_length        = int(get("spectrum_length", 1800))
    normalize_mixture      = bool(int(get("normalize_mixture", 1)))
    use_formula            = bool(int(get("use_formula", 1)))
    formula_tokenizer_path = get("formula_tokenizer_path", "./formula_tokenizer_local")
    max_formula_length     = int(get("max_formula_length", 64))

    d_model                = int(get("d_model", 128))
    encoder_layers         = int(get("encoder_layers", 4))
    slot_decoder_layers    = int(get("slot_decoder_layers", 2))
    encoder_heads          = int(get("encoder_attention_heads", 4))
    encoder_ffn_dim        = int(get("encoder_ffn_dim", 512))
    dropout                = float(get("dropout", 0.1))
    activation_function    = get("activation_function", "gelu")

    physics_lambda         = float(get("physics_lambda", 0.0))
    component_recon_lambda = float(get("component_recon_lambda", 0.6))
    conc_reg_lambda        = float(get("conc_reg_lambda", 0.05))
    disentangle_lambda     = float(get("disentangle_lambda", 0.01))
    disentangle_warmup_epochs = int(get("disentangle_warmup_epochs", 2))

    soft_label_enabled     = bool(int(get("soft_label_enabled", 0)))
    soft_label_gamma       = float(get("soft_label_gamma", 0.5))
    soft_label_min_conf    = float(get("soft_label_min_conf", 0.1))

    use_focal_loss         = bool(int(get("use_focal_loss", 0)))
    focal_gamma            = float(get("focal_gamma", 2.0))

    use_cfm                = bool(int(get("use_cfm", 0)))
    cfm_channels           = int(get("cfm_channels", 64))
    cfm_n_blocks           = int(get("cfm_n_blocks", 4))
    cfm_n_steps            = int(get("cfm_n_steps", 10))
    cfm_lambda             = float(get("cfm_lambda", 1.0))
    cfm_ramp_epochs        = int(get("cfm_ramp_epochs", 3))

    auto_pos_weight        = bool(int(get("auto_pos_weight", 1)))
    pos_weight_max         = float(get("pos_weight_max", 20.0))
    curriculum_training    = bool(int(get("curriculum_training", 1)))
    curriculum_stages      = cfg.get("curriculum_stages", [])

    threshold              = float(get("threshold", 0.5))
    gradient_clip_val      = float(get("gradient_clip_val", 1.0))
    warmup_ratio           = float(get("warmup_ratio", 0.1))
    early_stopping_patience = int(get("early_stopping_patience", 8))
    monitor_metric         = str(get("monitor_metric", "val_micro_f1"))
    num_workers            = int(get("num_workers", min(16, max(1, (os.cpu_count() or 8) // 2))))
    prefetch_factor        = int(get("prefetch_factor", 2))
    precision              = get("precision", "32-true")
    accelerator            = str(get("accelerator", "auto"))
    devices                = parse_devices(get("devices", 1))
    strategy               = str(get("strategy", "auto"))

    if data_path is None:
        parser.error("You must provide --data_path or set data_path in config_fg.yaml")

    pl.seed_everything(seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.benchmark = True

    all_files = find_parquet_files(data_path)
    n_val = max(1, int(len(all_files) * val_ratio))
    val_files = all_files[-n_val:]
    train_files = all_files[:-n_val] or all_files[:1]

    assert_required_column_in_all_files(all_files, ir_col)

    reserved = [
        ir_col, "ir_spectra", "IR", "ir", "spectrum",
        formula_col, "molecular_formula", "Formula", "formula",
        "Additional_smiles", "Percentage", "IR_target",
        "IR_components", "FG_components", "Concentrations",
    ]
    if fg_cols_arg is None:
        inferred_smiles_col, fg_candidates = infer_smiles_and_fg_cols(
            train_files[0], smiles_col=smiles_col, reserved_cols=reserved,
        )
        smiles_col = inferred_smiles_col
        common_cols = common_columns(train_files)
        fg_cols = [c for c in fg_candidates if c in common_cols]
        fg_binary = filter_binary_columns(train_files[0], fg_cols)
        if fg_binary:
            fg_cols = fg_binary
    else:
        fg_cols = fg_cols_arg

    if not fg_cols:
        raise ValueError(
            "No functional-group columns found after auto filtering. "
            "Please pass --fg_cols explicitly (comma-separated)."
        )

    log.info("Detected smiles column: %s", smiles_col if smiles_col is not None else "<not used>")
    log.info("Functional groups (%d): %s", len(fg_cols), fg_cols)

    formula_tokenizer = None
    formula_vocab_size = 0
    if use_formula:
        formula_tokenizer = AutoTokenizer.from_pretrained(formula_tokenizer_path)
        formula_vocab_size = formula_tokenizer.vocab_size

    collator = MixtureFGDataCollator(
        fg_cols=fg_cols,
        formula_tokenizer=formula_tokenizer,
        max_formula_length=max_formula_length,
    )

    # 课程训练阶段配置
    # 注意：curriculum_stages 中的 epochs 是每阶段独立的训练轮数（非累计）
    if curriculum_training and curriculum_stages:
        log.info("Curriculum training enabled with %d stages", len(curriculum_stages))
        training_stages = curriculum_stages
    else:
        log.info("Curriculum training disabled, using single stage")
        training_stages = [{
            "epochs": epochs,
            "conc_min": 0.1,
            "conc_max": 0.9,
        }]

    module = None
    total_epochs_trained = 0

    for stage_idx, stage in enumerate(training_stages):
        stage_epochs   = int(stage["epochs"])
        stage_conc_min = float(stage.get("conc_min", 0.1))
        stage_conc_max = float(stage.get("conc_max", 0.9))

        log.info("=" * 60)
        log.info(
            "Stage %d/%d: epochs=%d, conc=[%.2f, %.2f]",
            stage_idx + 1, len(training_stages),
            stage_epochs, stage_conc_min, stage_conc_max,
        )
        log.info("=" * 60)

        train_dataset = MixtureFGIterableDataset(
            parquet_files=train_files,
            fg_cols=fg_cols,
            n_compounds=n_compounds,
            max_n_samples=train_samples,
            smiles_col=smiles_col,
            ir_col=ir_col,
            formula_col=formula_col if use_formula else None,
            normalize=normalize_mixture,
            pad_len=spectrum_length,
            seed=seed + stage_idx,
            random_concentration=True,
            conc_min=stage_conc_min,
            conc_max=stage_conc_max,
        )
        val_dataset = MixtureFGIterableDataset(
            parquet_files=val_files,
            fg_cols=fg_cols,
            n_compounds=n_compounds,
            max_n_samples=val_samples,
            smiles_col=smiles_col,
            ir_col=ir_col,
            formula_col=formula_col if use_formula else None,
            normalize=normalize_mixture,
            pad_len=spectrum_length,
            seed=seed + 1000 + stage_idx,
            random_concentration=True,
            conc_min=stage_conc_min,
            conc_max=stage_conc_max,
        )

        loader_kwargs = {
            "batch_size": batch_size,
            "collate_fn": collator,
            "num_workers": num_workers,
            "pin_memory": torch.cuda.is_available(),
            "persistent_workers": num_workers > 0,
        }
        if num_workers > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor

        train_loader = DataLoader(train_dataset, drop_last=True, **loader_kwargs)
        val_loader   = DataLoader(val_dataset,   drop_last=False, **loader_kwargs)

        pos_weight = None
        if auto_pos_weight:
            try:
                pos_weight = estimate_pos_weight(train_files[0], fg_cols=fg_cols)
                pos_weight = [min(w, pos_weight_max) for w in pos_weight]
                log.info(
                    "Using estimated pos_weight from %s (max=%.1f)", train_files[0], pos_weight_max
                )
            except Exception as exc:
                log.warning("pos_weight estimation failed, fallback to unweighted BCE: %s", exc)

        config = MixtureFGConfig(
            num_labels=len(fg_cols),
            n_components=n_compounds,
            spectrum_length=spectrum_length,
            cnn_channels=[32, 128],
            d_model=d_model,
            encoder_layers=encoder_layers,
            slot_decoder_layers=slot_decoder_layers,
            encoder_attention_heads=encoder_heads,
            encoder_ffn_dim=encoder_ffn_dim,
            dropout=dropout,
            activation_function=activation_function,
            use_formula=use_formula,
            formula_vocab_size=formula_vocab_size,
            max_formula_length=max_formula_length,
            pos_weight=pos_weight,
            physics_lambda=physics_lambda,
            component_recon_lambda=component_recon_lambda,
            conc_reg_lambda=conc_reg_lambda,
            disentangle_lambda=disentangle_lambda,
            disentangle_warmup_epochs=disentangle_warmup_epochs,
            use_cfm=use_cfm,
            cfm_channels=cfm_channels,
            cfm_n_blocks=cfm_n_blocks,
            cfm_n_steps=cfm_n_steps,
        )

        _n_gpus = devices if isinstance(devices, int) and devices > 0 else 1
        steps_per_epoch = max(1, math.ceil(train_samples / (batch_size * _n_gpus)))
        total_steps = max(1, stage_epochs * steps_per_epoch)

        if module is None:
            module = MixtureFGTrainer(
                config=config,
                lr=lr,
                total_steps=total_steps,
                warmup_ratio=warmup_ratio,
                threshold=threshold,
                physics_lambda=physics_lambda,
                component_recon_lambda=component_recon_lambda,
                conc_reg_lambda=conc_reg_lambda,
                disentangle_lambda=disentangle_lambda,
                disentangle_warmup_epochs=disentangle_warmup_epochs,
                soft_label_enabled=soft_label_enabled,
                soft_label_gamma=soft_label_gamma,
                soft_label_min_conf=soft_label_min_conf,
                conc_match_w=float(get("conc_match_w", 0.3)),
                use_focal_loss=use_focal_loss,
                focal_gamma=focal_gamma,
                use_cfm=use_cfm,
                cfm_lambda=cfm_lambda,
                cfm_ramp_epochs=cfm_ramp_epochs,
            )
        else:
            # 后续阶段：继承权重，重置优化器和 LR 调度器
            module.lr = lr
            module.total_steps = total_steps
            module.warmup_ratio = warmup_ratio
            log.info("继承上一阶段模型权重，重置优化器和学习率调度器")

        checkpoint_dir = os.path.join(output_dir, f"checkpoints_stage{stage_idx + 1}")
        checkpoint_cb = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename=f"best-{{epoch:04d}}-{{{monitor_metric}:.4f}}",
            monitor=monitor_metric,
            mode="max",
            save_top_k=1,
            save_last=True,
            verbose=True,
        )
        early_stop_cb = EarlyStopping(
            monitor=monitor_metric,
            patience=early_stopping_patience,
            mode="max",
            verbose=True,
        )
        log.info("监控指标: %s，早停 patience: %d", monitor_metric, early_stopping_patience)
        lr_monitor = LearningRateMonitor(logging_interval="epoch")

        csv_logger      = CSVLogger(save_dir=output_dir, name=f"csv_logs_stage{stage_idx + 1}")
        log_dir         = os.path.join(output_dir, f"logs_stage{stage_idx + 1}")
        readable_logger = ReadableLogger(log_dir=log_dir, stage_name=f"stage{stage_idx + 1}")
        rich_progress   = RichProgressBar()

        if strategy == "auto" and isinstance(devices, int) and devices > 1:
            strategy = "ddp_spawn" if os.name == "nt" else "ddp"

        trainer_kwargs = dict(
            max_epochs=stage_epochs,
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            default_root_dir=output_dir,
            callbacks=[checkpoint_cb, early_stop_cb, lr_monitor, readable_logger, rich_progress],
            logger=csv_logger,
            gradient_clip_val=gradient_clip_val,
            log_every_n_steps=50,
            check_val_every_n_epoch=1,
            val_check_interval=0.25,
            enable_checkpointing=True,
            precision=precision,
        )
        if "use_distributed_sampler" in inspect.signature(pl.Trainer.__init__).parameters:
            trainer_kwargs["use_distributed_sampler"] = False
        trainer = pl.Trainer(**trainer_kwargs)

        log.info("Start training stage %d/%d", stage_idx + 1, len(training_stages))
        trainer.fit(module, train_loader, val_loader)

        total_epochs_trained += stage_epochs
        best_score = (
            checkpoint_cb.best_model_score.item()
            if checkpoint_cb.best_model_score is not None
            else 0.0
        )
        log.info(
            "Stage %d finished. Best %s: %.6f",
            stage_idx + 1, monitor_metric, best_score,
        )

    effective_config: Dict[str, object] = {
        "data_path": data_path,
        "output_dir": output_dir,
        "n_compounds": n_compounds,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "val_ratio": val_ratio,
        "seed": seed,
        "ir_col": ir_col,
        "smiles_col": smiles_col,
        "fg_cols": fg_cols,
        "spectrum_length": spectrum_length,
        "normalize_mixture": normalize_mixture,
        "d_model": d_model,
        "encoder_layers": encoder_layers,
        "slot_decoder_layers": slot_decoder_layers,
        "encoder_attention_heads": encoder_heads,
        "encoder_ffn_dim": encoder_ffn_dim,
        "dropout": dropout,
        "activation_function": activation_function,
        "physics_lambda": physics_lambda,
        "component_recon_lambda": component_recon_lambda,
        "conc_reg_lambda": conc_reg_lambda,
        "disentangle_lambda": disentangle_lambda,
        "threshold": threshold,
        "gradient_clip_val": gradient_clip_val,
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor,
        "precision": precision,
        "accelerator": accelerator,
        "devices": devices,
        "strategy": strategy,
    }

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "effective_config_fg.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(effective_config, f, allow_unicode=True, default_flow_style=False)

    log.info("=" * 60)
    log.info("All curriculum stages finished. Total epochs: %d", total_epochs_trained)


if __name__ == "__main__":
    main()
