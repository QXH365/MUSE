import os
import glob
import yaml
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader
from main_fg import filter_binary_columns
# 导入你现有的模块
from data_fg import MixtureFGIterableDataset, MixtureFGDataCollator, infer_smiles_and_fg_cols
from trainer_fg import MixtureFGTrainer
from transformers import AutoTokenizer
from model_fg import MixtureFGConfig
def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def main():
    # ==========================================
    # 1. 路径和配置 (请根据你的实际情况修改 ckpt_path)
    # ==========================================
    config_path = "config_fg1.yaml"
    # 【注意】请将下面的路径替换为你实际训练好的 checkpoint 路径
    ckpt_path = "./last.ckpt" 
    
    cfg = load_config(config_path)
    data_path = cfg.get("data_path", "../fg_data")
    ir_col = cfg.get("ir_col", "ir_spectra")
    spectrum_length = cfg.get("spectrum_length", 1800)
    n_compounds = cfg.get("n_compounds", 2)
    batch_size = 50  # 我们只需要验证大约50个样本

    print(f"正在加载配置和查找数据...")
    all_files = sorted(glob.glob(os.path.join(data_path, "**", "*.parquet"), recursive=True) 
                       or glob.glob(os.path.join(data_path, "*.parquet")))
    
    if not all_files:
        raise FileNotFoundError(f"在 {data_path} 下未找到数据文件")

    # 获取验证集文件（和训练时相同的逻辑）
    val_ratio = cfg.get("val_ratio", 0.1)
    n_val = max(1, int(len(all_files) * val_ratio))
    val_files = all_files[-n_val:]

    # 推断 FG 列
    reserved = [
        ir_col, "ir_spectra", "IR", "ir", "spectrum",
        cfg.get("formula_col", "molecular_formula"), "Formula", "formula",
        "Additional_smiles", "Percentage", "IR_target",
        "IR_components", "FG_components", "Concentrations",
    ]
    
    # 1. 粗略获取候选项
    _, fg_candidates = infer_smiles_and_fg_cols(
        val_files[0], 
        smiles_col=cfg.get("smiles_col"), 
        reserved_cols=reserved
    )
    
    # 2. 核心修复：调用你原有的过滤函数，剔除所有数组/序列列
    fg_cols = filter_binary_columns(val_files[0], fg_candidates)
    
    if not fg_cols:
        # 如果配置文件里显式指定了 fg_cols
        fg_cols_str = cfg.get("fg_cols", None)
        if fg_cols_str:
            fg_cols = [x.strip() for x in fg_cols_str.split(",") if x.strip()]
        else:
            raise ValueError("无法推断出纯标量的官能团列，请检查数据。")
            
    print(f"成功推断出 {len(fg_cols)} 个有效官能团列")

    # ==========================================
    # 2. 初始化 DataLoader
    # ==========================================
    print("正在构建数据加载器...")
    val_dataset = MixtureFGIterableDataset(
        parquet_files=val_files,
        fg_cols=fg_cols,
        n_compounds=n_compounds,
        max_n_samples=batch_size,
        ir_col=ir_col,
        normalize=True,
        pad_len=spectrum_length,
        seed=42,
        random_concentration=True
    )

    collator = MixtureFGDataCollator(fg_cols=fg_cols)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collator)

    # 获取一个 Batch 的数据
    batch = next(iter(val_loader))

    # ==========================================
    # 3. 加载模型
    # ==========================================
    print(f"正在从 {ckpt_path} 加载模型权重...")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}，请修改代码中的 ckpt_path 变量。")
    
    # 3.1 处理分子式 Tokenizer (如果开启了 use_formula)
    use_formula = bool(cfg.get("use_formula", 1))
    formula_vocab_size = 0
    if use_formula:
        tokenizer_path = cfg.get("formula_tokenizer_path", "./formula_tokenizer_local")
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            formula_vocab_size = tokenizer.vocab_size
        except Exception as e:
            print(f"警告: 无法加载 Tokenizer，将 formula_vocab_size 设为 0。错误信息: {e}")

    # 3.2 手动重建 Config 对象
    model_config = MixtureFGConfig(
        num_labels=len(fg_cols),
        n_components=n_compounds,
        spectrum_length=spectrum_length,
        d_model=cfg.get("d_model", 128),
        encoder_layers=cfg.get("encoder_layers", 4),
        slot_decoder_layers=cfg.get("slot_decoder_layers", 2),
        encoder_attention_heads=cfg.get("encoder_attention_heads", 4),
        encoder_ffn_dim=cfg.get("encoder_ffn_dim", 512),
        dropout=cfg.get("dropout", 0.1),
        activation_function=cfg.get("activation_function", "gelu"),
        use_formula=use_formula,
        formula_vocab_size=formula_vocab_size,
    )
        
    # 3.3 将重构的 config 手动传给 load_from_checkpoint
    trainer_module = MixtureFGTrainer.load_from_checkpoint(ckpt_path, config=model_config)
    model = trainer_module.model
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # ==========================================
    # 4. 执行推理
    # ==========================================
    print("正在进行模型推理...")
    with torch.no_grad():
        # 将数据移至设备
        encoder_input = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch["encoder_input"].items()}
        
        # 运行模型
        out = model(encoder_input=encoder_input)
        
        spectra_pred = out.spectra_pred.cpu().numpy()      # [B, K, L] 预测的纯光谱
        mixture_recon = out.mixture_recon.cpu().numpy()    # [B, L] 预测合成的混合光谱
        
    ir_mixture_gt = batch["encoder_input"]["IR"].numpy()   # [B, L] 真实的混合光谱
    ir_components_gt = batch["ir_components"].numpy()      # [B, K, L] 真实的纯光谱
    concentrations_gt = batch["concentrations_gt"].numpy() # [B, K] 真实浓度

    # ==========================================
    # 5. 匈牙利匹配与绘图
    # ==========================================
    print("绘制图像...")
    output_dir = "disentanglement_plots"
    os.makedirs(output_dir, exist_ok=True)
    
    # 选取前 5 个样本进行绘图展示 (避免一次性画50张图太拥挤)
    num_plots = min(5, spectra_pred.shape[0])
    x_axis = np.arange(spectrum_length)

    for b in range(num_plots):
        pred_k = spectra_pred[b]        # [K, L]
        gt_k = ir_components_gt[b]      # [K, L]
        conc = concentrations_gt[b]     # [K]
        
        # 计算代价矩阵 (基于预测和真实的 MSE) 并进行匹配
        cost = np.zeros((n_compounds, n_compounds))
        for i in range(n_compounds):
            for j in range(n_compounds):
                cost[i, j] = np.mean((pred_k[i] - gt_k[j]) ** 2)
                
        # 匈牙利算法分配
        pred_indices, gt_indices = linear_sum_assignment(cost)
        
        # 整理对齐后的预测光谱
        aligned_preds = np.zeros_like(pred_k)
        for p_idx, g_idx in zip(pred_indices, gt_indices):
            aligned_preds[g_idx] = pred_k[p_idx]

        # 开始绘图 (1 混合图 + K 个组分图)
        fig, axes = plt.subplots(n_compounds + 1, 1, figsize=(10, 4 * (n_compounds + 1)))
        fig.suptitle(f"Sample {b+1} - Disentanglement Validation", fontsize=16)

        # (1) 混合光谱对比
        ax = axes[0]
        ax.plot(x_axis, ir_mixture_gt[b], label="Ground Truth Mixture", color='black', alpha=0.7)
        ax.plot(x_axis, mixture_recon[b], label="Reconstructed Mixture (Predicted)", color='red', linestyle='--', alpha=0.7)
        ax.set_title("Mixture Spectrum Reconstruction")
        ax.set_ylabel("Intensity")
        ax.legend()
        ax.grid(True, linestyle=':', alpha=0.6)

        # (2) 各组分纯光谱对比
        for k_idx in range(n_compounds):
            ax = axes[k_idx + 1]
            ax.plot(x_axis, gt_k[k_idx], label=f"GT Component {k_idx+1} (Conc: {conc[k_idx]:.2f})", color='blue', alpha=0.7)
            ax.plot(x_axis, aligned_preds[k_idx], label=f"Predicted Component {k_idx+1}", color='orange', linestyle='--', alpha=0.7)
            ax.set_title(f"Pure Component {k_idx+1} Reconstruction")
            ax.set_ylabel("Intensity")
            if k_idx == n_compounds - 1:
                ax.set_xlabel("Wavenumber (Index)")
            ax.legend()
            ax.grid(True, linestyle=':', alpha=0.6)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f"sample_{b+1}_disentanglement.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"已保存图像: {save_path}")

    # ==========================================
    # 6. 计算所有 50 个样本的全局重构指标
    # ==========================================
    total_mse = 0.0
    for b in range(spectra_pred.shape[0]):
        pred_k = spectra_pred[b]
        gt_k = ir_components_gt[b]
        cost = np.zeros((n_compounds, n_compounds))
        for i in range(n_compounds):
            for j in range(n_compounds):
                cost[i, j] = np.mean((pred_k[i] - gt_k[j]) ** 2)
        
        pred_indices, gt_indices = linear_sum_assignment(cost)
        for p_idx, g_idx in zip(pred_indices, gt_indices):
            total_mse += cost[p_idx, g_idx]

    avg_mse = total_mse / (spectra_pred.shape[0] * n_compounds)
    print("=" * 50)
    print(f"验证完成！50个样本的组分光谱重构平均 MSE: {avg_mse:.6f}")
    print(f"图像已保存在 '{output_dir}' 文件夹中。")
    print("=" * 50)

if __name__ == "__main__":
    main()