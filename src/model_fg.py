"""
MixtureFGModel — 混合物红外光谱→官能团多标签分类

核心创新：
  1. 物理自洽可微分光谱解混（Beer-Lambert 约束）
       x̂ = Σ ĉ_k · ŝ_k ≈ x   (physics_loss)
  2. K 槽置换等变联合预测（TransformerDecoder + 匈牙利匹配）
       每次前向输出 K 组官能团预测，由训练器做最优匹配
  3. 分裂式表征解耦
       slot 后半段 z_struct → FG 分类
       slot 前半段 z_conc  → 光谱重建
       协方差惩罚强制二者独立
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import ModelOutput

from utils import sid


# ──────────────────────────────────────────────
# OT-CFM 模块（向量场网络）
# ──────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    """将标量时间步 t ∈ [0,1] 编码为 dim 维向量。"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, dtype=torch.float32, device=t.device)
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)   # [N, half]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [N, dim]
        return self.proj(emb)


class AdaLNBlock1D(nn.Module):
    """1D 残差块 + AdaLN 条件化：用 cond 向量生成 scale/shift 调制归一化层。"""
    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        n_groups = min(8, channels)
        self.norm  = nn.GroupNorm(n_groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=5, padding=2)
        self.act   = nn.SiLU()
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, channels * 2),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [N, C, L],  cond: [N, cond_dim]
        scale_shift = self.cond_proj(cond)           # [N, C*2]
        scale, shift = scale_shift.chunk(2, dim=1)   # [N, C] each
        h = self.norm(x)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.act(self.conv1(h))
        h = self.conv2(h)
        return x + h


class VectorFieldNet(nn.Module):
    """
    OT-CFM x-prediction 网络。
    输入 (x_t, t, z_conc)，直接预测目标纯组分光谱 x_1 = S_pure。

    训练损失：||f_θ(x_t, t, z_conc) - S_pure||²
    推理：Euler 积分，速度由 x-prediction 换算：v = (x1_hat - x_t) / (1 - t)
    """
    def __init__(
        self,
        spectrum_length: int,
        d_cond: int,       # = d_half（z_conc 维度）
        channels: int = 64,
        n_blocks: int = 4,
    ):
        super().__init__()
        cond_dim = d_cond * 2          # z_conc + time_embed 拼接
        self.time_embed  = SinusoidalTimeEmbedding(d_cond)
        self.input_proj  = nn.Conv1d(1, channels, kernel_size=7, padding=3)
        self.blocks      = nn.ModuleList([
            AdaLNBlock1D(channels, cond_dim) for _ in range(n_blocks)
        ])
        self.out_norm = nn.GroupNorm(min(8, channels), channels)
        self.out_proj = nn.Conv1d(channels, 1, kernel_size=1)
        # 零初始化输出层：训练初期不干扰其他损失
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        x_t:    torch.Tensor,   # [N, L]
        t:      torch.Tensor,   # [N]  in [0, 1]
        z_conc: torch.Tensor,   # [N, d_cond]
    ) -> torch.Tensor:           # [N, L]
        t_emb = self.time_embed(t)                     # [N, d_cond]
        cond  = torch.cat([z_conc, t_emb], dim=-1)     # [N, cond_dim]
        h = self.input_proj(x_t.unsqueeze(1))          # [N, C, L]
        for block in self.blocks:
            h = block(h, cond)
        h = self.out_norm(h)
        return self.out_proj(h).squeeze(1)             # [N, L]

    @torch.no_grad()
    def integrate(
        self,
        x_mix:  torch.Tensor,   # [N, L]  初始状态 = 混合光谱
        z_conc: torch.Tensor,   # [N, d_cond]
        n_steps: int = 10,
    ) -> torch.Tensor:           # [N, L]
        """Euler 积分从 x_0=x_mix 到 x_1=S_pure（仅推理时调用）。"""
        x = x_mix.clone()
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t_val = float(i) * dt
            t_tensor = torch.full(
                (x.shape[0],), t_val, device=x.device, dtype=x.dtype
            )
            x1_hat = self(x, t_tensor, z_conc)
            if i < n_steps - 1:
                denom = max(1.0 - t_val, 1e-4)
                x = x + dt * (x1_hat - x) / denom
            else:
                x = x1_hat          # 最后一步直接取预测值
        return x


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def _conv1d_out_len(in_len: int, kernel_size: int, stride: int, padding: int) -> int:
    """精确计算 Conv1d 输出长度（修复原代码的 // 3 近似）。"""
    return math.floor((in_len + 2 * padding - kernel_size) / stride) + 1


# ──────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────

class MixtureFGConfig(PretrainedConfig):
    model_type = "mixture_fg"

    def __init__(
        self,
        num_labels: int = 1,
        n_components: int = 2,
        spectrum_length: int = 1800,
        cnn_channels: List[int] = None,
        d_model: int = 128,
        encoder_layers: int = 4,
        slot_decoder_layers: int = 2,
        encoder_attention_heads: int = 4,
        encoder_ffn_dim: int = 512,
        dropout: float = 0.1,
        activation_function: str = "gelu",
        use_formula: bool = False,
        formula_vocab_size: int = 0,
        pos_weight: Optional[List[float]] = None,
        # 物理重建损失权重（Beer-Lambert 约束）
        physics_lambda: float = 0.2,
        # 各组分纯光谱重建损失权重
        component_recon_lambda: float = 0.1,
        # 浓度回归损失权重
        conc_reg_lambda: float = 0.05,
        # 解耦协方差惩罚权重
        disentangle_lambda: float = 0.01,
        # 解耦 warmup（前 N 个 epoch 不启用协方差惩罚）
        disentangle_warmup_epochs: int = 2,
        # OT-CFM 向量场网络
        use_cfm: bool = False,
        cfm_channels: int = 64,
        cfm_n_blocks: int = 4,
        cfm_n_steps: int = 10,
        max_formula_length: int = 64,
        **kwargs,
    ):
        if "id2label" not in kwargs or kwargs["id2label"] is None:
            kwargs["id2label"] = {i: f"LABEL_{i}" for i in range(num_labels)}
        if "label2id" not in kwargs or kwargs["label2id"] is None:
            kwargs["label2id"] = {v: k for k, v in kwargs["id2label"].items()}
        kwargs["num_labels"] = num_labels
        super().__init__(**kwargs)

        self.n_components = n_components
        self.spectrum_length = spectrum_length
        self.cnn_channels = cnn_channels or [32, 128]
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.slot_decoder_layers = slot_decoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.dropout = dropout
        self.activation_function = activation_function
        self.use_formula = use_formula
        self.formula_vocab_size = formula_vocab_size
        self.max_formula_length = max_formula_length
        self.pos_weight = pos_weight
        self.physics_lambda = physics_lambda
        self.component_recon_lambda = component_recon_lambda
        self.conc_reg_lambda = conc_reg_lambda
        self.disentangle_lambda = disentangle_lambda
        self.disentangle_warmup_epochs = disentangle_warmup_epochs
        self.use_cfm = use_cfm
        self.cfm_channels = cfm_channels
        self.cfm_n_blocks = cfm_n_blocks
        self.cfm_n_steps = cfm_n_steps


# ──────────────────────────────────────────────
# 输出结构
# ──────────────────────────────────────────────

@dataclass
class MultiLabelOutput(ModelOutput):
    loss: Optional[torch.Tensor] = None          # 总损失（由 Trainer 赋值）
    logits: Optional[torch.Tensor] = None        # [B, K, G] 官能团 logits
    spectra_pred: Optional[torch.Tensor] = None  # [B, K, L] 预测的各组分纯光谱
    conc_pred: Optional[torch.Tensor] = None     # [B, K] 预测的各组分浓度（softmax）
    mixture_recon: Optional[torch.Tensor] = None # [B, L] 重合成混合光谱
    physics_loss: Optional[torch.Tensor] = None  # 物理重建损失（标量）
    loss_dict: Optional[Dict[str, torch.Tensor]] = None
    z_struct: Optional[torch.Tensor] = None      # [B, K, d_half] 结构表征
    z_conc: Optional[torch.Tensor] = None        # [B, K, d_half] 浓度/重建表征


# ──────────────────────────────────────────────
# 主模型
# ──────────────────────────────────────────────

class MixtureFGModel(PreTrainedModel):
    """
    架构流水线：
      混合光谱 [B, L]
        → CNN stem/downsample → shallow_feat [B, C0, L]  &  deep_feat [B, C1, S]
        → 投影 + 位置编码 → [B, S, d]
        → [可选] 分子式全局上下文 token 前缀
        → TransformerEncoder → enc_out [B, T, d]

      K 个槽位（DETR 风格解码器）：
        初始化：learnable slot_queries [1, K, d]
                [可选] + 各组分分子式嵌入（槽 k 由公式 k 条件化）
                [可选] + 浓度嵌入（槽 k 由已知浓度 c_k 条件化）
        TransformerDecoder 交叉注意 enc_out → slots [B, K, d]

      分裂：
        z_struct = slots[:, :, :d//2]   [B, K, d//2]  → 官能团头
        z_conc   = slots[:, :, d//2:]   [B, K, d//2]  → 光谱解码头

      输出：
        logits      [B, K, G]  ← 由 Trainer 做匈牙利匹配计算损失
        spectra_pred [B, K, L] ← 各组分重建光谱
        conc_pred   [B, K]     ← 浓度预测（softmax，和为 1）
        mixture_recon [B, L]   ← Beer-Lambert: x̂ = Σ ĉ_k · ŝ_k
        physics_loss (scalar)  ← ||x̂ - x||
    """

    config_class = MixtureFGConfig

    def __init__(self, config: MixtureFGConfig):
        super().__init__(config)
        self.config = config

        C0 = config.cnn_channels[0]
        C1 = config.cnn_channels[1]
        d = config.d_model
        K = config.n_components

        assert d % 2 == 0, "d_model 必须为偶数（用于 struct/conc 等分）"
        self.d_half = d // 2

        # ── CNN 主干 ──────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv1d(1, C0, kernel_size=5, padding=2),
            nn.BatchNorm1d(C0),
            nn.GELU(),
        )
        self.downsample = nn.Sequential(
            nn.Conv1d(C0, C1, kernel_size=5, stride=3, padding=2),
            nn.BatchNorm1d(C1),
            nn.GELU(),
        )

        # 精确计算下采样后序列长度（修复原来的 //3 近似）
        self.seq_len = _conv1d_out_len(
            config.spectrum_length, kernel_size=5, stride=3, padding=2
        )

        # ── 投影 & 位置编码 ───────────────────────────
        self.projection = nn.Linear(C1, d)
        self.pos_encoder = nn.Parameter(torch.zeros(1, self.seq_len, d))
        nn.init.normal_(self.pos_encoder, std=0.02)

        # ── 分子式嵌入（可选）────────────────────────
        if config.use_formula:
            self.formula_embedding = nn.Embedding(config.formula_vocab_size, d)
            self.formula_pos_encoder = nn.Parameter(torch.zeros(1, config.max_formula_length, d))
            nn.init.normal_(self.formula_pos_encoder, std=0.02)
        else:
            self.formula_embedding = None
            self.formula_pos_encoder = None

        # ── 浓度编码器（将已知浓度条件化到槽位初始化）──
        self.conc_encoder = nn.Sequential(
            nn.Linear(1, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )

        # ── 共享 Transformer 编码器 ───────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.encoder_attention_heads,
            dim_feedforward=config.encoder_ffn_dim,
            dropout=config.dropout,
            activation=config.activation_function,
            batch_first=True,
            norm_first=True,   # Pre-LN 更稳定
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.encoder_layers,
            norm=nn.LayerNorm(d),
        )

        # ── K 槽 TransformerDecoder ───────────────────
        self.slot_queries = nn.Parameter(torch.zeros(1, K, d))
        nn.init.normal_(self.slot_queries, std=0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.encoder_attention_heads,
            dim_feedforward=config.encoder_ffn_dim,
            dropout=config.dropout,
            activation=config.activation_function,
            batch_first=True,
            norm_first=True,
        )
        self.slot_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.slot_decoder_layers,
            norm=nn.LayerNorm(d),
        )

        # ── 官能团分类头（作用于 z_struct）────────────
        d_half = self.d_half
        self.fg_head = nn.Sequential(
            nn.LayerNorm(d_half),
            nn.Linear(d_half, d),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(d, config.num_labels),
        )

        # ── 浓度预测头（作用于完整 slot）────────────
        self.conc_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

        # ── 光谱解码头（作用于 z_conc）───────────────
        # N_SPEC_TOKENS：解码器输出的初始空间 token 数。
        # MLP 将 z_conc 映射到 C1 × N 个特征，reshape 为 [C1, N] 后
        # 用线性插值升采样到目标长度，给每个组分提供独立的谱形骨架，
        # 避免旧版"常数广播→转置卷积"的退化表示。
        _N = 8
        self._n_spec_tokens = _N
        self.spectral_mlp = nn.Sequential(
            nn.LayerNorm(d_half),
            nn.Linear(d_half, d),
            nn.GELU(),
            nn.Linear(d, C1 * _N),   # 输出 C1×N 个空间特征
        )
        # 插值升采样后的局部平滑卷积（替代原转置卷积）
        self.spec_refine = nn.Conv1d(C1, C1, kernel_size=7, padding=3)
        # Skip connection（浅层特征）
        self.skip_proj = nn.Conv1d(C0, C1, kernel_size=1)
        self.decode_fuse = nn.Sequential(
            nn.Conv1d(C1 * 2, C1, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.reconstruct = nn.Conv1d(C1, 1, kernel_size=1)

        # ── OT-CFM 向量场网络（在 _init_weights 之后创建，保留零初始化）──
        self.vf_net: Optional[VectorFieldNet] = None   # 占位，下面条件创建

        # ── pos_weight（用于不平衡标签）──────────────
        if config.pos_weight is not None:
            pw = torch.as_tensor(config.pos_weight, dtype=torch.float32)
            self.register_buffer("pos_weight", pw, persistent=False)
        else:
            self.pos_weight = None

        self._init_weights()
        # _init_weights 之后再创建 vf_net，保留其输出层的零初始化
        if config.use_cfm:
            self.vf_net = VectorFieldNet(
                spectrum_length=config.spectrum_length,
                d_cond=self.d_half,
                channels=config.cfm_channels,
                n_blocks=config.cfm_n_blocks,
            )

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ── 编码 ──────────────────────────────────────────
    def encode(
        self,
        ir_mixture: torch.Tensor,                    # [B, L]
        formula_ids: Optional[torch.Tensor] = None,  # [B, K, seq]
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns:
            enc_out       : [B, T, d]
            shallow_feat  : [B, C0, L]
            formula_pooled: [B, K, d] 或 None（各组分分子式嵌入，供槽位初始化用）
        """
        # CNN
        x = ir_mixture.unsqueeze(1)          # [B, 1, L]
        shallow_feat = self.stem(x)           # [B, C0, L]
        deep_feat = self.downsample(shallow_feat)  # [B, C1, S]

        # 投影 + 位置编码
        features = self.projection(deep_feat.transpose(1, 2))  # [B, S, d]
        features = features + self.pos_encoder                  # [B, S, d]

        formula_pooled = None
        if formula_ids is not None and self.formula_embedding is not None:
            B, K, seq_f = formula_ids.shape
            flat = formula_ids.reshape(B * K, seq_f)
            emb = self.formula_embedding(flat)                                # [B*K, seq, d]
            emb = emb + self.formula_pos_encoder[:, :seq_f, :]
            formula_pooled = emb.mean(dim=1).reshape(B, K, -1)               # [B, K, d]

            # 全局分子式上下文：K 个组分均值，前置于 IR 特征序列
            global_ctx = formula_pooled.mean(dim=1, keepdim=True)            # [B, 1, d]
            features = torch.cat([global_ctx, features], dim=1)              # [B, 1+S, d]

        enc_out = self.transformer_encoder(features)  # [B, T, d]
        return enc_out, shallow_feat, formula_pooled

    # ── 槽位解码 ─────────────────────────────────────
    def decode_slots(
        self,
        enc_out: torch.Tensor,                               # [B, T, d]
        formula_pooled: Optional[torch.Tensor] = None,       # [B, K, d]
        conc_input: Optional[torch.Tensor] = None,           # [B, K]
    ) -> torch.Tensor:                                       # [B, K, d]
        """
        K 槽位初始化策略（由强到弱叠加）：
          1. 可学习基础查询 slot_queries [1, K, d]
          2. 分子式条件化：槽 k 接收组分 k 的分子式嵌入（去除排列歧义）
          3. 浓度条件化：槽 k 接收已知浓度 c_k，引导注意力强度
        然后经 TransformerDecoder 交叉注意 enc_out。
        """
        B = enc_out.shape[0]
        slots = self.slot_queries.expand(B, -1, -1).clone()  # [B, K, d]

        # 分子式条件化（当提供分子式时，完全消除槽位排列歧义）
        if formula_pooled is not None:
            slots = slots + formula_pooled  # [B, K, d]

        # 浓度条件化（已知浓度时提供额外的强度先验）
        if conc_input is not None:
            conc_emb = self.conc_encoder(conc_input.unsqueeze(-1))  # [B, K, d]
            slots = slots + conc_emb

        # TransformerDecoder：slots 作为 query，enc_out 作为 memory
        slots = self.slot_decoder(tgt=slots, memory=enc_out)  # [B, K, d]
        return slots

    # ── 光谱解码 ──────────────────────────────────────
    def decode_spectra(
        self,
        z_conc: torch.Tensor,        # [B, K, d_half]
        shallow_feat: torch.Tensor,  # [B, C0, L]
    ) -> torch.Tensor:               # [B, K, L]
        """
        从 z_conc 重建 K 个组分的纯光谱。

        解码流程：
          1. MLP：z_conc [B, K, d_half] → [B*K, C1 * N]，N 为初始空间 token 数
          2. reshape → [B*K, C1, N]：每个组分独立的 N 个谱形锚点
          3. F.interpolate（线性）→ [B*K, C1, L]：平滑升采样到目标长度
          4. spec_refine（Conv1d）：局部平滑，增加谱峰细节
          5. U-Net skip 连接：拼接共享浅层特征后融合，补充高频细节
          6. reconstruct：逐点投影到单通道光谱

        相比旧版"单向量常数广播→转置卷积"，此方案给每个组分提供
        N 个独立的空间锚点，不同组分可以在 N 维度上形成不同的谱形骨架，
        从而真正区分各组分的光谱形态。
        """
        B, K, d_h = z_conc.shape
        L = shallow_feat.shape[-1]
        C1 = self.config.cnn_channels[-1]
        N = self._n_spec_tokens

        # Skip 连接只需计算一次，所有组分共享
        skip = self.skip_proj(shallow_feat)  # [B, C1, L]

        # 逐 K 解码：每次只处理 [B, C1, L]，峰值显存从 ~5 GB 降至 ~2 GB（B=512）
        spectra_list = []
        for k in range(K):
            z_k = z_conc[:, k, :]                                         # [B, d_h]

            # ── 1. MLP：z_k → N 个空间 token ──────────────
            dec = self.spectral_mlp(z_k)                                  # [B, C1 * N]
            dec = dec.reshape(B, C1, N)                                   # [B, C1, N]

            # ── 2. 线性插值升采样到目标光谱长度 ──────────────
            up = F.interpolate(dec, size=L, mode="linear", align_corners=False)  # [B, C1, L]

            # ── 3. 局部平滑卷积（增加谱峰宽度细节）──────────
            up = self.spec_refine(up)                                     # [B, C1, L]

            # ── 4. Skip 连接融合 ───────────────────────────
            fused = self.decode_fuse(torch.cat([up, skip], dim=1))       # [B, C1, L]
            spectra_list.append(self.reconstruct(fused).squeeze(1))      # [B, L]

        return torch.stack(spectra_list, dim=1)  # [B, K, L]

    # ── OT-CFM 训练损失（Trainer 调用） ───────────────
    def compute_cfm_loss(
        self,
        z_conc: torch.Tensor,          # [B, K, d_half]
        x_mix: torch.Tensor,           # [B, L]
        matched_ir_comp: torch.Tensor, # [B, K, L]  匈牙利匹配后的真值
        t: torch.Tensor,               # [B]  ∈ [0,1]，由 Trainer 采样
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        OT-CFM x-prediction 损失。
        构建插值状态 x_t = (1-t)*x_mix + t*S_pure，预测 S_pure，
        损失 = ||f_θ(x_t, t, z_conc) - S_pure||²。
        """
        B, K, L = matched_ir_comp.shape
        t_bk    = t.unsqueeze(1).expand(B, K)                # [B, K]
        x_exp   = x_mix.unsqueeze(1).expand(B, K, L)         # [B, K, L]
        x_t     = (1.0 - t_bk.unsqueeze(-1)) * x_exp \
                + t_bk.unsqueeze(-1) * matched_ir_comp        # [B, K, L]

        x_t_flat = x_t.reshape(B * K, L)
        t_flat   = t_bk.reshape(B * K)
        z_flat   = z_conc.reshape(B * K, -1)
        target   = matched_ir_comp.reshape(B * K, L)

        x1_hat = self.vf_net(x_t_flat, t_flat, z_flat)       # [B*K, L]
        loss   = F.mse_loss(x1_hat, target)
        return loss, x1_hat.reshape(B, K, L)

    # ── OT-CFM 推理积分（eval 时调用） ────────────────
    def integrate_spectra(
        self,
        x_mix:  torch.Tensor,  # [B, L]
        z_conc: torch.Tensor,  # [B, K, d_half]
        n_steps: int,
    ) -> torch.Tensor:          # [B, K, L]
        B, K, d_h = z_conc.shape
        L = x_mix.shape[-1]
        x_init = x_mix.unsqueeze(1).expand(B, K, L).reshape(B * K, L)
        z_flat = z_conc.reshape(B * K, d_h)
        result = self.vf_net.integrate(x_init, z_flat, n_steps=n_steps)
        return result.reshape(B, K, L)

    # ── Beer-Lambert 物理重建损失 ──────────────────────
    def physics_recon_loss(
        self,
        mixture_recon: torch.Tensor,  # [B, L]
        ir_mixture: torch.Tensor,     # [B, L]
    ) -> torch.Tensor:
        """
        x̂ = Σ ĉ_k · ŝ_k 应逼近真实混合光谱 x。
        组合 L1（对异常值鲁棒）+ SID（光谱形状感知）。
        """
        l1 = F.l1_loss(mixture_recon, ir_mixture)

        eps = 1e-8
        pred_pos = F.softplus(mixture_recon)
        tgt_pos = F.softplus(ir_mixture)
        pred_prob = pred_pos / (pred_pos.sum(dim=-1, keepdim=True) + eps)
        tgt_prob = tgt_pos / (tgt_pos.sum(dim=-1, keepdim=True) + eps)
        sid_loss = sid(pred_prob, tgt_prob)

        return l1 + 0.5 * sid_loss

    # ── 前向传播 ───────────────────────────────────────
    def forward(
        self,
        encoder_input: Dict[str, torch.Tensor],
        encoder_pad_mask: Optional[torch.Tensor] = None,
        fg_labels: Optional[torch.Tensor] = None,          # [B, K, G] — 透传给 Trainer
        ir_components: Optional[torch.Tensor] = None,      # [B, K, L] — 透传
        concentrations_gt: Optional[torch.Tensor] = None,  # [B, K]    — 透传
        **kwargs,
    ) -> MultiLabelOutput:
        ir_mixture = encoder_input["IR"]                        # [B, L]
        formula_ids = encoder_input.get("Formulas")             # [B, K, seq] or None
        conc_input = encoder_input.get("Concentrations")        # [B, K] or None

        # ── 编码 ──
        enc_out, shallow_feat, formula_pooled = self.encode(ir_mixture, formula_ids)

        # ── K 槽解码 ──
        slots = self.decode_slots(enc_out, formula_pooled, conc_input)  # [B, K, d]

        # ── 分裂：前半 → 结构，后半 → 浓度/重建 ──
        z_struct = slots[:, :, :self.d_half]   # [B, K, d_half]
        z_conc   = slots[:, :, self.d_half:]   # [B, K, d_half]

        # ── 官能团预测 ──
        logits = self.fg_head(z_struct)  # [B, K, G]

        # ── 浓度预测（从完整 slot，softmax 保证和为 1）──
        conc_logits = self.conc_head(slots).squeeze(-1)  # [B, K]
        conc_pred = F.softmax(conc_logits, dim=-1)        # [B, K]

        # ── 光谱解码 ──
        # 训练时始终用结构解码头：避免 CFM t=0 预测与 comp_rec_loss 产生梯度冲突。
        # 推理时若 vf_net 存在，则用 OT-CFM 积分输出精细化纯谱。
        if self.vf_net is not None and not self.training:
            spectra_pred = self.integrate_spectra(
                ir_mixture, z_conc, n_steps=self.config.cfm_n_steps
            )
        else:
            spectra_pred = self.decode_spectra(z_conc, shallow_feat)  # [B, K, L]

        # ── Beer-Lambert 合成（仅用于监控，不参与训练损失）──
        mixture_recon = (spectra_pred * conc_pred.unsqueeze(-1)).sum(dim=1)  # [B, L]
        if self.config.physics_lambda > 0:
            phy_loss = self.physics_recon_loss(mixture_recon, ir_mixture)
        else:
            phy_loss = None

        return MultiLabelOutput(
            logits=logits,
            spectra_pred=spectra_pred,
            conc_pred=conc_pred,
            mixture_recon=mixture_recon,
            physics_loss=phy_loss,
            z_struct=z_struct,
            z_conc=z_conc,
        )
