import logging
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

logger = logging.getLogger(__name__)

# --- Formula Constraint ---

def parse_formula(formula: str) -> Dict[str, int]:
    """解析分子式为元素计数字典，如 'C6H12O6' -> {'C': 6, 'H': 12, 'O': 6}"""
    if not formula:
        return {}
    import re
    pattern = r'([A-Z][a-z]?)(\d*)'
    matches = re.findall(pattern, formula)
    result = {}
    for element, count in matches:
        result[element] = int(count) if count else 1
    return result

def smiles_matches_formula(smiles: str, target_formula: Dict[str, int]) -> bool:
    """检查 SMILES 是否符合目标分子式"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False
        mol_formula = rdMolDescriptors.CalcMolFormula(mol)
        mol_dict = parse_formula(mol_formula)
        return mol_dict == target_formula
    except Exception:
        return False

# --- Metrics ---

def clean_sample(sample: str, canonicalise: bool) -> str:
    """Clean sampled string from a model."""
    sample = sample.replace("<bos>", "").replace("<pad>", "").replace("<eos>", "").replace(" ", "")
    if canonicalise:
        mol = Chem.MolFromSmiles(sample)
        sample = Chem.MolToSmiles(mol) if mol else None
    return sample

def calc_sampling_metrics(
    samples: List[List[str]],
    targets: List[str],
    classes: List[Any] = None,
    molecules: bool = True,
    logging: bool = False,
) -> Dict[str, float]:
    """Calculate Top-N accuracies for a model."""
    RDLogger.DisableLog("rdApp.*")
    n_beams = len(samples[0])
    prediction_df = pd.DataFrame({"predictions": samples, "targets": targets})
    if classes:
        prediction_df["prediction_classes"] = classes

    prediction_df["predictions_clean"] = prediction_df["predictions"].map(
        lambda prediction: [clean_sample(pred, molecules) for pred in prediction]
    )
    prediction_df["targets_clean"] = prediction_df["targets"].map(
        lambda target: clean_sample(target, molecules)
    )

    prediction_df["rank"] = prediction_df.apply(
        lambda row: (
            row["predictions_clean"].index(row["targets_clean"])
            if row["targets_clean"] in row["predictions_clean"]
            else n_beams
        ),
        axis=1,
    )

    metrics = {}
    for i in range(n_beams):
        if classes:
            for cl in prediction_df["prediction_classes"].unique():
                cls_df = prediction_df[prediction_df["prediction_classes"] == cl]
                top_n_acc = float((cls_df["rank"] <= i).sum() / len(cls_df))
                if float(cl) not in metrics:
                    metrics[float(cl)] = {}
                metrics[float(cl)][f"Top-{i + 1}"] = top_n_acc
                if logging:
                    logger.info(f"Class: {cl}. Top-{i + 1}: {top_n_acc:.3f}")
        else:
            top_n_acc = float((prediction_df["rank"] <= i).sum() / len(prediction_df))
            metrics[f"Top-{i + 1}"] = top_n_acc
            if logging:
                logger.info(f"Top-{i + 1}: {top_n_acc:.3f}")
    return metrics

# --- Spectral Losses ---

def kl_div(p: torch.Tensor, q: torch.Tensor, reduction: Optional[str] = None, eps: float = 1e-16):
    q = q.clamp(min=eps)
    p = p.clamp(min=eps)
    kl = p * (p / q).log()
    if reduction == "batchmean":
        return kl.sum() / p.shape[0]
    elif reduction == "sum":
        return kl.sum()
    else:
        return kl.sum(dim=-1)

def sid(x: torch.Tensor, y: torch.Tensor):
    """Spectral Information Divergence."""
    return kl_div(x, y, reduction="batchmean") + kl_div(y, x, reduction="batchmean")

# --- Hungarian Matching Utilities ---

def compute_hungarian_assignment(
    cost_matrix: torch.Tensor,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    对一批代价矩阵计算最优排列匹配。

    Args:
        cost_matrix: [B, K, K] tensor，无需梯度，应在 torch.no_grad() 中计算。

    Returns:
        长度为 B 的列表，每个元素是 (row_ind, col_ind)。
        语义：预测 row_ind[k] → 目标 col_ind[k]。
        对于完整方阵，row_ind 始终为 [0,1,...,K-1]，col_ind 给出最优目标排列。
    """
    from scipy.optimize import linear_sum_assignment

    cost_np = cost_matrix.detach().cpu().numpy()
    B = cost_np.shape[0]
    assignments = []
    for b in range(B):
        ri, ci = linear_sum_assignment(cost_np[b])
        assignments.append((ri, ci))
    return assignments


def reorder_by_assignment(
    tensor: torch.Tensor,
    assignments: List[Tuple[np.ndarray, np.ndarray]],
) -> torch.Tensor:
    """
    按匈牙利匹配结果对 tensor 的第 1 维（K）重排序。

    对应关系：预测 i → 目标 col_ind[i]，因此将目标按 col_ind 重排后
    就与预测逐槽对齐。

    Args:
        tensor: [B, K, ...] tensor
        assignments: 来自 compute_hungarian_assignment 的结果列表

    Returns:
        重排后的 [B, K, ...] tensor（与原 tensor 共享存储，若后续需要
        原始顺序请先 clone）。
    """
    B, K = tensor.shape[0], tensor.shape[1]
    device = tensor.device

    # 构建置换索引 [B, K]
    perm = torch.zeros(B, K, dtype=torch.long, device=device)
    for b, (ri, ci) in enumerate(assignments):
        # ri = [0,1,...,K-1]（完整匹配），ci 为对应最优目标索引
        perm[b] = torch.tensor(ci, dtype=torch.long, device=device)

    if tensor.dim() == 2:  # [B, K]
        return torch.gather(tensor, 1, perm)
    elif tensor.dim() == 3:  # [B, K, D]
        D = tensor.shape[2]
        return torch.gather(tensor, 1, perm.unsqueeze(-1).expand(-1, -1, D))
    else:
        raise ValueError(f"reorder_by_assignment: 不支持的 tensor 维度 {tensor.dim()}")

# --- Helper Modules ---

class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)
