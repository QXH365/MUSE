import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d
from torch.utils.data import IterableDataset

logger = logging.getLogger(__name__)


@dataclass
class PatchPreprocessor:
    """Split spectra into overlapping patches with optional interpolation and masking."""

    patch_size: int
    stride: Optional[int] = None
    masking: bool = False
    interpolation: bool = False
    mean: float = 0.0
    std: float = 1.0

    def __post_init__(self) -> None:
        if self.stride is None:
            self.stride = self.patch_size // 2

    def initialise_from_parquet(self, parquet_file: str, ir_col: str = "IR", n_rows: int = 200) -> None:
        df = pd.read_parquet(parquet_file, columns=[ir_col]).iloc[:n_rows]
        spectra = np.asarray(df[ir_col].tolist(), dtype=np.float32)
        nonzero = spectra[spectra != 0]
        if nonzero.size == 0:
            self.mean = 0.0
            self.std = 1.0
        else:
            self.mean = float(nonzero.mean())
            self.std = float(nonzero.std() + 1e-8)
        logger.info("PatchPreprocessor initialized: mean=%.6f, std=%.6f", self.mean, self.std)

    def _interpolate(self, spectra: Sequence[float]) -> np.ndarray:
        old_x = np.arange(400, 4000 if len(spectra) == 1800 else 3982, 2)
        new_x = np.arange(650, 3900, 2)
        return interp1d(old_x, spectra)(new_x).astype(np.float32)

    def __call__(self, spectra: List[Sequence[float]]) -> Tuple[torch.Tensor, torch.Tensor]:
        size_mask = [len(s) if s is not None else -1 for s in spectra]
        max_size = max(size_mask) if max(size_mask) != -1 else 500

        fixed: List[Sequence[float]] = []
        for spec in spectra:
            fixed.append(spec if spec is not None else [0.0] * max_size)

        if self.interpolation:
            fixed = [self._interpolate(s) for s in fixed]

        spectra_tensor = torch.as_tensor(np.asarray(fixed, dtype=np.float32))
        standardised = (spectra_tensor - self.mean) / self.std

        _, seq_len = standardised.shape
        patches: List[torch.Tensor] = []
        for i in range(0, seq_len - self.patch_size + 1, self.stride):
            patches.append(standardised[:, i : i + self.patch_size])

        if not patches:
            patches = [torch.nn.functional.pad(standardised, (0, self.patch_size - seq_len))]

        patched = torch.stack(patches, dim=1)  # [B, N, P]

        if self.masking:
            attention_mask = patched.sum(-1) == 0
        else:
            attention_mask = torch.stack(
                [torch.full((patched.shape[1],), size_mask[i] == -1) for i in range(patched.shape[0])]
            )
        return patched, attention_mask


def normalize_spectrum_batch(spectra: np.ndarray) -> np.ndarray:
    """Vectorized min-max normalization for [B, L] spectra with non-negative clamp."""
    spectra = np.maximum(spectra, 0.0)
    min_vals = spectra.min(axis=1, keepdims=True)
    max_vals = spectra.max(axis=1, keepdims=True)
    denom = max_vals - min_vals
    safe_denom = np.where(denom == 0, 1.0, denom)
    normalized = (spectra - min_vals) / safe_denom
    normalized[denom.squeeze(-1) == 0] = 0.0
    return normalized


def _parse_spectrum(s: Any, pad_len: int = 1800) -> np.ndarray:
    if isinstance(s, str):
        try:
            import ast
            s = ast.literal_eval(s)
        except Exception:
            s = []
    s_list = list(s) if s is not None else []
    if len(s_list) < pad_len:
        s_list = s_list + [0.0] * (pad_len - len(s_list))
    elif len(s_list) > pad_len:
        s_list = s_list[:pad_len]
    return np.asarray(s_list, dtype=np.float32)


def _parse_spectra_batch(raw_list: List[Any], pad_len: int) -> np.ndarray:
    """
    向量化批量解析光谱，避免逐条 Python 循环。

    快速路径：列中元素已是等长 list/ndarray，直接 np.array 一次性转换。
    慢速回退：字符串编码或不等长序列，仍逐条处理（通常不发生）。
    """
    if not raw_list:
        return np.zeros((0, pad_len), dtype=np.float32)

    first = raw_list[0]

    # 快速路径：元素为数值序列（list/ndarray），尝试直接向量化
    if not isinstance(first, str):
        try:
            arr = np.array(raw_list, dtype=np.float32)  # [N, L_raw]
            if arr.ndim == 2:
                L_raw = arr.shape[1]
                if L_raw == pad_len:
                    return arr
                elif L_raw < pad_len:
                    pad = np.zeros((arr.shape[0], pad_len - L_raw), dtype=np.float32)
                    return np.concatenate([arr, pad], axis=1)
                else:
                    return np.ascontiguousarray(arr[:, :pad_len])
        except (ValueError, TypeError):
            pass  # 不等长序列，回退到慢速路径

    # 慢速回退：字符串编码或参差不齐序列
    import ast
    n = len(raw_list)
    spectra = np.zeros((n, pad_len), dtype=np.float32)
    for i, s in enumerate(raw_list):
        if isinstance(s, str):
            try:
                s = ast.literal_eval(s)
            except Exception:
                s = []
        if s is None:
            continue
        arr = np.asarray(s, dtype=np.float32)
        L = min(len(arr), pad_len)
        spectra[i, :L] = arr[:L]
    return spectra


def infer_smiles_and_fg_cols(
    parquet_file: str,
    smiles_col: Optional[str] = None,
    reserved_cols: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], List[str]]:
    """
    Infer smiles column and functional-group columns.
    """
    reserved = set(reserved_cols or [])
    try:
        import pyarrow.parquet as pq
        columns = list(pq.read_schema(parquet_file).names)
    except Exception:
        columns = list(pd.read_parquet(parquet_file, columns=None).columns)

    if smiles_col is None:
        if "smiles" in columns:
            smiles_col = "smiles"
        elif "Smiles" in columns:
            smiles_col = "Smiles"
        else:
            smiles_col = None

    if smiles_col is not None:
        reserved.add(smiles_col)
    fg_cols = [c for c in columns if c not in reserved]
    if not fg_cols:
        raise ValueError("No functional-group columns found after excluding reserved columns.")
    return smiles_col, fg_cols


def _load_fg_shard(
    parquet_file: str,
    smiles_col: Optional[str],
    ir_col: str,
    fg_cols: Sequence[str],
    pad_len: int,
    formula_col: Optional[str] = None,
    row_stride: int = 1,
    row_offset: int = 0,
    row_range: Optional[Tuple[float, float]] = None,  # (start_frac, end_frac)，单文件训练/验证划分用
) -> Dict[str, Any]:
    try:
        import pyarrow.parquet as pq
        schema_cols = set(pq.read_schema(parquet_file).names)
    except Exception:
        schema_cols = set(pd.read_parquet(parquet_file).columns)

    if ir_col not in schema_cols:
        raise ValueError(f"IR column '{ir_col}' not found in shard.")

    available_fg = [c for c in fg_cols if c in schema_cols]
    read_cols = [ir_col, *available_fg]
    if smiles_col and smiles_col in schema_cols:
        read_cols.append(smiles_col)
    if formula_col and formula_col in schema_cols:
        read_cols.append(formula_col)
    df = pd.read_parquet(parquet_file, columns=read_cols)

    # 单文件训练/验证行级划分
    if row_range is not None:
        n = len(df)
        start = int(n * row_range[0])
        end   = int(n * row_range[1])
        df = df.iloc[start:end].reset_index(drop=True)

    req = [ir_col]
    if formula_col and formula_col in df.columns:
        req.append(formula_col)
    if smiles_col and smiles_col in df.columns:
        req.append(smiles_col)
    df = df.dropna(subset=req)
    if df.empty:
        raise ValueError("Shard becomes empty after dropna on required columns.")

    if row_stride > 1:
        row_idx = np.arange(len(df))
        df = df.iloc[row_idx % row_stride == row_offset]
        if df.empty:
            raise ValueError(
                f"Shard becomes empty after row-level sharding (stride={row_stride}, offset={row_offset})."
            )

    fg_values = np.zeros((len(df), len(fg_cols)), dtype=np.float32)
    if available_fg:
        fill_vals = df.loc[:, available_fg].fillna(0).astype(np.float32).to_numpy(copy=True)
        idx_map = {name: i for i, name in enumerate(fg_cols)}
        for j, name in enumerate(available_fg):
            fg_values[:, idx_map[name]] = fill_vals[:, j]

    smiles_values = df[smiles_col].astype(str).tolist() if (smiles_col and smiles_col in df.columns) else None
    formula_values = (
        df[formula_col].astype(str).tolist() if (formula_col and formula_col in df.columns) else None
    )
    raw_ir = df[ir_col].tolist()
    spectra = _parse_spectra_batch(raw_ir, pad_len)

    return {
        "smiles": smiles_values,
        "formula": formula_values,
        "spectra": spectra,
        "fg": fg_values,
    }


class MixtureFGIterableDataset(IterableDataset):
    """
    Streaming mixture dataset for functional-group prediction.

    与原设计的关键区别：
      每次 yield 一个样本对应一整个混合物事件，包含全部 K 个组分的信息。
      这样 model 可以联合预测所有组分的官能团，并配合匈牙利匹配做置换等变学习。

    样本结构：
      IR            : [L]    混合光谱（模型输入）
      IR_components : [K, L] 各纯组分光谱（重建监督目标）
      FG_components : [K, G] 各组分官能团标签
      Concentrations: [K]    各组分浓度（和为 1）
      Formulas      : list[K str]  分子式（可选）
      Smiles        : list[K str]  SMILES（可选）
    """

    def __init__(
        self,
        parquet_files: List[str],
        fg_cols: Sequence[str],
        n_compounds: int,
        max_n_samples: int,
        smiles_col: Optional[str] = None,
        ir_col: str = "ir_spectra",
        formula_col: Optional[str] = "molecular_formula",
        compounds_ratio: Optional[List[float]] = None,
        normalize: bool = True,
        pad_len: int = 1800,
        seed: int = 42,
        shard_batch_size: int = 128,
        random_concentration: bool = True,
        conc_min: float = 0.1,
        conc_max: float = 0.9,
        row_range: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        if not parquet_files:
            raise ValueError("parquet_files cannot be empty.")
        if n_compounds < 1:
            raise ValueError("n_compounds must be >= 1.")
        if not fg_cols:
            raise ValueError("fg_cols cannot be empty.")
        self.parquet_files = parquet_files
        self.fg_cols = list(fg_cols)
        self.n_compounds = n_compounds
        self.max_n_samples = max_n_samples
        self.smiles_col = smiles_col
        self.ir_col = ir_col
        self.formula_col = formula_col
        self.compounds_ratio = (
            compounds_ratio if compounds_ratio is not None else [1.0 / n_compounds] * n_compounds
        )
        self.normalize = normalize
        self.pad_len = pad_len
        self.seed = seed
        self.shard_batch_size = shard_batch_size
        self.random_concentration = random_concentration
        self.conc_min = conc_min
        self.conc_max = conc_max
        self.row_range = row_range

        self._w = np.asarray(self.compounds_ratio, dtype=np.float32)
        self._w = self._w / max(self._w.sum(), 1e-8)

        # 分片缓存：key = (shard_path, row_stride, row_offset)
        # 使用 persistent_workers=True 时 worker 进程长驻，缓存跨 epoch 有效，
        # 彻底消除每轮对同一 parquet 文件的反复磁盘读取。
        self._shard_cache: Dict[Tuple, Optional[Dict]] = {}

    def __len__(self) -> int:
        world_size = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        return math.ceil(self.max_n_samples / world_size)

    def _sample_concentrations(
        self, rng: np.random.RandomState, batch_size: int
    ) -> np.ndarray:
        """在浓度单纯形约束下采样，支持 n_compounds >= 2。"""
        K = self.n_compounds
        if self.random_concentration:
            if K == 2:
                # 二元混合：在 [conc_min, conc_max] 均匀采样第一组分
                ratio_first = rng.uniform(self.conc_min, self.conc_max, size=batch_size)
                return np.stack([ratio_first, 1.0 - ratio_first], axis=1).astype(np.float32)
            else:
                # 多组分：Dirichlet 采样后 clip 保证最小浓度
                alpha = np.ones(K)
                raw = rng.dirichlet(alpha, size=batch_size).astype(np.float32)
                # 保证每个组分至少 conc_min（softly）
                raw = np.clip(raw, self.conc_min, None)
                row_sums = raw.sum(axis=1, keepdims=True)
                return raw / row_sums
        else:
            return np.tile(self._w, (batch_size, 1)).astype(np.float32)

    def __iter__(self) -> Generator[Dict[str, Any], None, None]:
        world_size = 1
        rank = 0
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank = torch.distributed.get_rank()

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        rank_target = math.ceil(self.max_n_samples / world_size)
        per_worker = math.ceil(rank_target / num_workers) if num_workers > 0 else 0
        target_count = min(per_worker, rank_target - worker_id * per_worker)
        target_count = max(target_count, 0)
        seed = self.seed + rank * 100003 + worker_id * 1009

        rank_files = self.parquet_files[rank::world_size]
        rank_row_stride = 1
        rank_row_offset = 0
        if not rank_files:
            rank_files = self.parquet_files
            rank_row_stride = world_size
            rank_row_offset = rank

        worker_files = rank_files[worker_id::num_workers]
        worker_row_stride = 1
        worker_row_offset = 0
        if not worker_files:
            worker_files = rank_files
            worker_row_stride = num_workers
            worker_row_offset = worker_id

        shard_files = worker_files
        row_stride = rank_row_stride * worker_row_stride
        row_offset = rank_row_offset * worker_row_stride + worker_row_offset

        if target_count <= 0 or not shard_files:
            return

        rng = np.random.RandomState(seed)
        shard_order = list(range(len(shard_files)))
        rng.shuffle(shard_order)

        samples_yielded = 0
        shard_cycle = 0

        while samples_yielded < target_count:
            shard_idx = shard_order[shard_cycle % len(shard_order)]
            shard_path = shard_files[shard_idx]
            shard_cycle += 1

            # ── 分片缓存：优先从 self._shard_cache 取，避免反复磁盘 I/O ──
            cache_key = (shard_path, row_stride, row_offset)
            if cache_key not in self._shard_cache:
                try:
                    loaded = _load_fg_shard(
                        parquet_file=shard_path,
                        smiles_col=self.smiles_col,
                        ir_col=self.ir_col,
                        fg_cols=self.fg_cols,
                        formula_col=self.formula_col,
                        pad_len=self.pad_len,
                        row_stride=row_stride,
                        row_offset=row_offset,
                    )
                    self._shard_cache[cache_key] = loaded
                except Exception as exc:
                    if row_stride > 1 and "row-level sharding" in str(exc):
                        fallback_key = (shard_path, 1, 0)
                        if fallback_key not in self._shard_cache:
                            try:
                                self._shard_cache[fallback_key] = _load_fg_shard(
                                    parquet_file=shard_path,
                                    smiles_col=self.smiles_col,
                                    ir_col=self.ir_col,
                                    fg_cols=self.fg_cols,
                                    formula_col=self.formula_col,
                                    pad_len=self.pad_len,
                                    row_stride=1,
                                    row_offset=0,
                                )
                                logger.warning(
                                    "Fallback to non-sharded rows for tiny shard on rank=%d worker=%d: %s",
                                    rank, worker_id, shard_path,
                                )
                            except Exception as inner_exc:
                                self._shard_cache[fallback_key] = None
                                logger.warning("Skip shard %s: %s", shard_path, inner_exc)
                        self._shard_cache[cache_key] = self._shard_cache[fallback_key]
                    else:
                        self._shard_cache[cache_key] = None
                        logger.warning("Skip shard %s: %s", shard_path, exc)

            shard = self._shard_cache[cache_key]
            if shard is None:
                continue

            n = shard["spectra"].shape[0]
            if n < self.n_compounds:
                logger.warning(
                    "Skip shard %s: rows=%d < n_compounds=%d",
                    shard_path, n, self.n_compounds,
                )
                continue

            max_rounds_per_shard = max(
                10,
                min(100, target_count // max(self.shard_batch_size * len(shard_files), 1)),
            )
            rounds = 0

            while samples_yielded < target_count and rounds < max_rounds_per_shard:
                chosen = rng.randint(0, n, size=(self.shard_batch_size, self.n_compounds))
                # 快速去重：排序后检查相邻差异
                sorted_idx = np.sort(chosen, axis=1)
                unique_mask = np.all(np.diff(sorted_idx, axis=1) != 0, axis=1)
                chosen = chosen[unique_mask]
                if chosen.shape[0] == 0:
                    rounds += 1
                    continue

                batch_size = chosen.shape[0]
                batch_ratios = self._sample_concentrations(rng, batch_size)  # [B, K]

                selected_spectra = shard["spectra"][chosen]  # [B, K, L]
                combined_batch = (selected_spectra * batch_ratios[:, :, None]).sum(axis=1)  # [B, L]
                if self.normalize:
                    combined_batch = normalize_spectrum_batch(combined_batch)
                    # 纯组分光谱必须与混合光谱使用同样的归一化，
                    # 否则 comp_rec_loss 和 physics_loss 的目标域不一致，
                    # 模型会退化为对所有槽输出混合光谱本身。
                    # reshape 为 [B*K, L] → 逐谱归一化 → reshape 回 [B, K, L]
                    B_loc, K_loc, L_loc = selected_spectra.shape
                    selected_spectra = normalize_spectrum_batch(
                        selected_spectra.reshape(B_loc * K_loc, L_loc)
                    ).reshape(B_loc, K_loc, L_loc)

                selected_fg = shard["fg"][chosen]  # [B, K, G]

                selected_smiles = None
                if shard["smiles"] is not None:
                    selected_smiles = np.asarray(shard["smiles"], dtype=object)[chosen]  # [B, K]

                selected_formula = None
                if shard["formula"] is not None:
                    selected_formula = np.asarray(shard["formula"], dtype=object)[chosen]  # [B, K]

                for row_idx in range(batch_size):
                    if samples_yielded >= target_count:
                        return

                    sample: Dict[str, Any] = {
                        "IR": combined_batch[row_idx],                          # [L]
                        "IR_components": selected_spectra[row_idx].copy(),      # [K, L]
                        "FG_components": selected_fg[row_idx].copy(),           # [K, G]
                        "Concentrations": batch_ratios[row_idx].copy(),         # [K]
                    }

                    if selected_smiles is not None:
                        sample["Smiles"] = [
                            str(selected_smiles[row_idx, k]) for k in range(self.n_compounds)
                        ]

                    if selected_formula is not None:
                        sample["Formulas"] = [
                            str(selected_formula[row_idx, k]) for k in range(self.n_compounds)
                        ]

                    yield sample
                    samples_yielded += 1
                    if samples_yielded >= target_count:
                        return

                rounds += 1


class MixtureFGDataCollator:
    """
    将流式样本整理为 tensor，适配新的混合物级别（per-mixture）格式。

    输出 batch 结构：
      encoder_input:
        IR            : [B, L]       混合光谱（模型输入）
        Concentrations: [B, K]       各组分浓度
        Formulas      : [B, K, seq]  分子式 token（可选）
      fg_labels       : [B, K, G]   官能团多标签目标
      ir_components   : [B, K, L]   纯组分光谱（重建目标）
      concentrations_gt: [B, K]     浓度真值（与 encoder_input['Concentrations'] 相同）
    """

    def __init__(
        self,
        fg_cols: Sequence[str],
        formula_tokenizer: Optional[Any] = None,
        max_formula_length: int = 64,
    ):
        self.fg_cols = list(fg_cols)
        self.formula_tokenizer = formula_tokenizer
        self.max_formula_length = max_formula_length

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(batch)
        K = len(batch[0]["Concentrations"])

        ir_mixture = torch.as_tensor(
            np.stack([item["IR"] for item in batch], axis=0), dtype=torch.float32
        )  # [B, L]
        ir_components = torch.as_tensor(
            np.stack([item["IR_components"] for item in batch], axis=0), dtype=torch.float32
        )  # [B, K, L]
        fg_components = torch.as_tensor(
            np.stack([item["FG_components"] for item in batch], axis=0), dtype=torch.float32
        )  # [B, K, G]
        concentrations = torch.as_tensor(
            np.stack([item["Concentrations"] for item in batch], axis=0), dtype=torch.float32
        )  # [B, K]

        encoder_input: Dict[str, torch.Tensor] = {
            "IR": ir_mixture,
            "Concentrations": concentrations,
        }

        # 分子式 tokenize：将 B×K 个分子式展开 → tokenize → reshape 回 [B, K, seq]
        if self.formula_tokenizer is not None and "Formulas" in batch[0]:
            all_formulas = [f for item in batch for f in item["Formulas"]]  # B*K 个字符串
            tok = self.formula_tokenizer(
                all_formulas,
                padding="max_length",
                max_length=self.max_formula_length,
                truncation=True,
                return_tensors="pt",
            )
            encoder_input["Formulas"] = tok["input_ids"].reshape(B, K, -1)  # [B, K, seq]

        return {
            "encoder_input": encoder_input,
            "encoder_pad_mask": None,
            "fg_labels": fg_components,           # [B, K, G]
            "ir_components": ir_components,        # [B, K, L]
            "concentrations_gt": concentrations,   # [B, K]
        }
