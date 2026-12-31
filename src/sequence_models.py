"""
ERA 222 Deep Learning Final Project — Non-CNN Sequence Paradigms (E7 & E8)

Implements two genuinely distinct deep learning sequence architectures for fair head-to-head
comparison against E0 (`Badminton1DCNN`) and E4 (`MultiModalBadmintonNet` SE-ResTCN) on the
exact same 3-modality Stage-A-recovered ShuttleSet inputs:

  1. `MultiModalBiLSTM` (E7 — Recurrent Paradigm, ~730K params):
       - Modality projection stems + Learned Gated Cross-Modal Fusion
       - 2-Layer Bidirectional LSTM capturing forward/backward temporal momentum & deceleration
       - Temporal Self-Attention Pooling + Global Max Pool -> 12-class classifier

  2. `CrossModalBiLSTMTransformer` (E8 — Flagship Hybrid Paradigm, ~1.05M params):
       - Modality projection stems (Pose+Bio 148ch, Court 12ch, Shuttle+Physics 22ch)
       - Cross-Modal Multi-Head Attention (`Q = Shuttle`, `K/V = Pose+Court`, 4 heads)
       - Learned Gated Residual Fusion + Learnable Positional Embeddings (T=30)
       - Bidirectional LSTM layer (ordered sequential momentum bias)
       - 2-Layer Pre-Norm Multi-Head Transformer Encoder (4 heads, 30x30 global self-attention)
       - Returns exact (B, 30, 30) self-attention & cross-attention matrices for explainability!
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import torch
import torch.nn as nn

try:
    from src.data_pipeline import STROKE_CLASSES, TARGET_LEN
    from src.multimodal_model import TemporalAttentionPool, count_parameters
except ImportError:
    from data_pipeline import STROKE_CLASSES, TARGET_LEN
    from multimodal_model import TemporalAttentionPool, count_parameters


class ModalityStem1D(nn.Module):
    """Lightweight local projection stem mapping raw modality channels to d_out."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PreNormTransformerBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + GELU FFN block returning exact (B, T, T) attn weights."""

    def __init__(
        self,
        d_model: int = 192,
        n_heads: int = 4,
        dim_ff: int = 384,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False) -> Tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm1(x)
        attn_out, attn_w = self.mha(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, attn_w


class MultiModalBiLSTM(nn.Module):
    """
    Experiment E7 (Recurrent Paradigm):
      Modality Stems -> Gated Cross-Modal Fusion -> 2-Layer Bidirectional LSTM -> Temporal Attention.
    """

    def __init__(
        self,
        pose_ch: int = 148,
        court_ch: int = 12,
        shuttle_ch: int = 22,
        hidden_size: int = 112,
        num_classes: int = 12,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.pose_stem = ModalityStem1D(pose_ch, 112, dropout=0.15)
        self.court_stem = ModalityStem1D(court_ch, 32, dropout=0.10)
        self.shuttle_stem = ModalityStem1D(shuttle_ch, 64, dropout=0.10)

        fused_dim = 112 + 32 + 64  # 208
        self.gate_net = nn.Sequential(
            nn.Conv1d(fused_dim, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(64, 3, kernel_size=1),
            nn.Sigmoid(),
        )

        self.lstm = nn.LSTM(
            input_size=fused_dim,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25,
        )
        out_dim = hidden_size * 2  # 224
        self.skip_proj = nn.Linear(fused_dim, out_dim)
        self.out_norm = nn.LayerNorm(out_dim)

        self.attn_pool = TemporalAttentionPool(out_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        pose_x: torch.Tensor,
        court_x: torch.Tensor,
        shuttle_x: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        hp = self.pose_stem(pose_x)        # (B, 112, T)
        hc = self.court_stem(court_x)      # (B,  32, T)
        hs = self.shuttle_stem(shuttle_x)  # (B,  64, T)

        cat = torch.cat([hp, hc, hs], dim=1)  # (B, 208, T)
        gates = self.gate_net(cat)            # (B, 3, T)
        gated = torch.cat(
            [hp * gates[:, 0:1, :], hc * gates[:, 1:2, :], hs * gates[:, 2:3, :]],
            dim=1,
        )

        seq = gated.transpose(1, 2)                 # (B, T, 208)
        lstm_out, _ = self.lstm(seq)                # (B, T, 224)
        h = self.out_norm(lstm_out + self.skip_proj(seq))  # Residual + LayerNorm

        h_c = h.transpose(1, 2)                     # (B, 224, T)
        attn_feat, attn_w = self.attn_pool(h_c)
        max_feat = h_c.max(dim=-1).values
        logits = self.head(torch.cat([attn_feat, max_feat], dim=-1))

        if return_extras:
            return logits, {"temporal_attn": attn_w, "modality_gates": gates}
        return logits


class CrossModalBiLSTMTransformer(nn.Module):
    """
    Experiment E8 (Flagship Hybrid Paradigm):
      1. Modality Projection Stems (Pose+Bio -> 128, Court -> 32, Shuttle+Physics -> 96)
      2. Cross-Modal Multi-Head Attention (Q = Shuttle, K/V = Pose+Court, 4 heads)
      3. Learned Gated Fusion -> d_model=192 + Learnable Positional Embeddings
      4. Bidirectional LSTM (ordered sequential momentum inductive bias)
      5. 2-Layer Pre-Norm Multi-Head Transformer Encoder (4 heads, global 30x30 self-attention)
      6. Temporal Attention Pool + Global Max Pool -> 12-class classifier
    """

    def __init__(
        self,
        pose_ch: int = 148,
        court_ch: int = 12,
        shuttle_ch: int = 22,
        d_model: int = 192,
        n_heads: int = 4,
        seq_len: int = TARGET_LEN,
        num_classes: int = 12,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.pose_stem = ModalityStem1D(pose_ch, 128, dropout=0.15)
        self.court_stem = ModalityStem1D(court_ch, 32, dropout=0.10)
        self.shuttle_stem = ModalityStem1D(shuttle_ch, 96, dropout=0.10)

        # Cross-Modal Multi-Head Attention: Shuttle Queries attend over Pose+Court Keys/Values
        self.pc_kv_proj = nn.Linear(128 + 32, 96)
        self.cross_norm_q = nn.LayerNorm(96)
        self.cross_norm_kv = nn.LayerNorm(96)
        self.cross_mha = nn.MultiheadAttention(embed_dim=96, num_heads=4, dropout=0.15, batch_first=True)
        self.cross_out_norm = nn.LayerNorm(96)

        # Learned Gated Cross-Modal Fusion into Transformer d_model
        fused_dim = 128 + 32 + 96  # 256
        self.gate_net = nn.Sequential(
            nn.Conv1d(fused_dim, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(64, 3, kernel_size=1),
            nn.Sigmoid(),
        )
        self.in_proj = nn.Sequential(
            nn.Linear(fused_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

        # Ordered sequential momentum layer (Bidirectional LSTM)
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.lstm_norm = nn.LayerNorm(d_model)
        self.lstm_drop = nn.Dropout(0.15)

        # 2-Layer Pre-Norm Global Multi-Head Transformer Encoder
        self.tf_block1 = PreNormTransformerBlock(d_model=d_model, n_heads=n_heads, dim_ff=d_model * 2, dropout=0.18)
        self.tf_block2 = PreNormTransformerBlock(d_model=d_model, n_heads=n_heads, dim_ff=d_model * 2, dropout=0.18)
        self.final_norm = nn.LayerNorm(d_model)

        self.attn_pool = TemporalAttentionPool(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, 128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        pose_x: torch.Tensor,
        court_x: torch.Tensor,
        shuttle_x: torch.Tensor,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        hp = self.pose_stem(pose_x)        # (B, 128, T)
        hc = self.court_stem(court_x)      # (B,  32, T)
        hs = self.shuttle_stem(shuttle_x)  # (B,  96, T)

        # Cross-Modal Attention: Shuttle queries attend to Pose+Court context
        pc_seq = torch.cat([hp, hc], dim=1).transpose(1, 2)  # (B, T, 160)
        kv = self.cross_norm_kv(self.pc_kv_proj(pc_seq))     # (B, T, 96)
        q = self.cross_norm_q(hs.transpose(1, 2))            # (B, T, 96)
        cross_out, cross_w = self.cross_mha(q, kv, kv, need_weights=return_extras, average_attn_weights=True)
        hs_enh = self.cross_out_norm(hs.transpose(1, 2) + cross_out).transpose(1, 2)  # (B, 96, T)

        # Gated fusion
        cat = torch.cat([hp, hc, hs_enh], dim=1)  # (B, 256, T)
        gates = self.gate_net(cat)                # (B, 3, T)
        gated = torch.cat(
            [hp * gates[:, 0:1, :], hc * gates[:, 1:2, :], hs_enh * gates[:, 2:3, :]],
            dim=1,
        )

        x = self.in_proj(gated.transpose(1, 2)) + self.pos_emb[:, : pose_x.shape[-1], :]  # (B, T, 192)

        # Bidirectional LSTM residual layer
        lstm_out, _ = self.bilstm(x)
        x = self.lstm_norm(x + self.lstm_drop(lstm_out))

        # 2-Layer Global Multi-Head Transformer Encoder
        x, _ = self.tf_block1(x, need_weights=False)
        x, self_attn_w = self.tf_block2(x, need_weights=return_extras)
        x = self.final_norm(x)

        x_c = x.transpose(1, 2)  # (B, 192, T)
        attn_feat, attn_w = self.attn_pool(x_c)
        max_feat = x_c.max(dim=-1).values
        logits = self.head(torch.cat([attn_feat, max_feat], dim=-1))

        if return_extras:
            return logits, {
                "temporal_attn": attn_w,
                "modality_gates": gates,
                "self_attn": self_attn_w,
                "cross_attn": cross_w,
            }
        return logits


if __name__ == "__main__":
    B, T = 4, TARGET_LEN
    px = torch.randn(B, 148, T)
    cx = torch.randn(B, 12, T)
    sx = torch.randn(B, 22, T)

    m7 = MultiModalBiLSTM(num_classes=len(STROKE_CLASSES))
    m8 = CrossModalBiLSTMTransformer(num_classes=len(STROKE_CLASSES))
    m7.eval(); m8.eval()

    o7, ex7 = m7(px, cx, sx, return_extras=True)
    o8, ex8 = m8(px, cx, sx, return_extras=True)
    assert o7.shape == (B, 12) and o8.shape == (B, 12)
    assert ex8["self_attn"].shape == (B, T, T) and ex8["cross_attn"].shape == (B, T, T)

    # Quick CPU single-sample latency check
    p1, c1, s1 = px[:1], cx[:1], sx[:1]
    with torch.no_grad():
        for _ in range(10):
            _ = m7(p1, c1, s1); _ = m8(p1, c1, s1)
        t0 = time.perf_counter()
        for _ in range(50):
            _ = m7(p1, c1, s1)
        lat7 = (time.perf_counter() - t0) / 50 * 1000
        t1 = time.perf_counter()
        for _ in range(50):
            _ = m8(p1, c1, s1)
        lat8 = (time.perf_counter() - t1) / 50 * 1000

    print(f"E7 MultiModalBiLSTM            OK | Params={count_parameters(m7):,} | CPU={lat7:.2f} ms/clip")
    print(f"E8 CrossModalBiLSTMTransformer OK | Params={count_parameters(m8):,} | CPU={lat8:.2f} ms/clip | SelfAttn={tuple(ex8['self_attn'].shape)}")
