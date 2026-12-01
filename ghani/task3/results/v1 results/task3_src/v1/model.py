"""Packed Decoder-Only Character-Level Meta-ICL Transformer (pure PyTorch).

- 32-token vocab (see common.tokenizer), no positional embeddings (RoPE).
- Pre-Norm blocks: RMSNorm -> MHA(RoPE, SDPA) -> SwiGLU FFN.
- KV-cache support: forward(input_ids, past_kv, use_cache) -> (logits, new_kv).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 32
    max_seq_len: int = 2048
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int = 64
    ffn_dim: int = 1536
    rope_base: float = 10000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    @staticmethod
    def v1_base() -> "ModelConfig":
        return ModelConfig()

    @staticmethod
    def tiny() -> "ModelConfig":
        return ModelConfig(
            d_model=128,
            n_layers=2,
            n_heads=4,
            head_dim=32,
            ffn_dim=256,
        )

    @staticmethod
    def from_dict(d: dict) -> "ModelConfig":
        return ModelConfig(**{k: v for k, v in d.items() if k in ModelConfig.__dataclass_fields__})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x.to(dtype)).to(dtype)


def _rope_cos_sin(seq_len: int, head_dim: int, base: float, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [T, D]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]; cos/sin: [T, D] (half-spectrum duplicated -> use first D/2)
    d = x.shape[-1]
    x_a = x[..., : d // 2]
    x_b = x[..., d // 2 :]
    cos_h = cos[:, : d // 2].unsqueeze(0).unsqueeze(0)  # [1,1,T,D/2]
    sin_h = sin[:, : d // 2].unsqueeze(0).unsqueeze(0)
    return torch.cat([x_a * cos_h - x_b * sin_h, x_b * cos_h + x_a * sin_h], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.rope_base = cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, past_kv, use_cache: bool,
                rope_cos: torch.Tensor, rope_sin: torch.Tensor):
        B, T, _ = x.shape
        H, D = self.n_heads, self.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, D).permute(2, 0, 3, 1, 4)  # [3,B,H,T,D]
        q, k, v = qkv[0], qkv[1], qkv[2]

        past_len = 0 if past_kv is None else past_kv[0].shape[2]
        # q and the new k/v tokens occupy absolute positions past_len..past_len+T-1
        cos_t = rope_cos[past_len : past_len + T].to(q.dtype)
        sin_t = rope_sin[past_len : past_len + T].to(q.dtype)
        q = _apply_rope(q, cos_t, sin_t)
        k = _apply_rope(k, cos_t, sin_t)
        # v unchanged

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=2)
            v = torch.cat([pv, v], dim=2)

        kv_len = k.shape[2]
        if T == 1 and past_len > 0:
            attn_mask = None
            is_causal = False
        elif past_kv is None and T > 1:
            attn_mask = None
            is_causal = True
        else:
            # q_len>1 with existing past: vectorized causal mask, no Python loop
            q_pos = past_len + torch.arange(T, device=x.device)[:, None]
            k_pos = torch.arange(kv_len, device=x.device)[None, :]
            neg = torch.tensor(float("-inf"), device=x.device, dtype=q.dtype)
            zero = torch.tensor(0.0, device=x.device, dtype=q.dtype)
            attn_mask = torch.where(k_pos > q_pos, neg, zero).view(1, 1, T, kv_len)
            is_causal = False

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, dropout_p=0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        y = self.o_proj(y)
        new_kv = (k, v) if use_cache else None
        return y, new_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, past_kv, use_cache: bool,
                rope_cos: torch.Tensor, rope_sin: torch.Tensor):
        a, new_kv = self.attn(self.norm1(x), past_kv, use_cache, rope_cos, rope_sin)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x, new_kv


class Task3Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight
        # Precompute RoPE tables once for max_seq_len (non-persistent buffers)
        cos, sin = _rope_cos_sin(cfg.max_seq_len, cfg.head_dim, cfg.rope_base,
                                 torch.device("cpu"), torch.float32)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_kv=None,
        use_cache: bool = False,
    ):
        """input_ids: [B, T]. past_kv: tuple per layer of (k, v) each [B,H,T_past,D].

        Returns (logits [B,T,V], new_kv tuple per layer or None).
        """
        x = self.embed(input_ids)
        new_kvs = []
        for i, blk in enumerate(self.blocks):
            pkv = past_kv[i] if past_kv is not None else None
            x, nkv = blk(x, pkv, use_cache, self.rope_cos, self.rope_sin)
            if use_cache:
                new_kvs.append(nkv)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, (tuple(new_kvs) if use_cache else None)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
