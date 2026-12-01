"""v2 Word-Interleaved Bi-Directional Encoder-Decoder Transformer (~47M).

Self-contained (no v1 imports): RMSNorm, RoPE, SwiGLU, encoder layers with
padding mask, decoder layers with causal self-attn (self_kv) + cross-attn
(cross_kv / memory). All linear shapes verified against spec.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer_v2 import VOCAB_SIZE, N_ROLE, N_WPOS, N_CPOS, N_RCPOS


# ----------------------------- primitives ---------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (x * self.weight.float()).to(dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, ffn_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def _rope_table(max_len: int, head_dim: int, base: float):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)  # [T, D/2]


def _apply_rope(x, cos, sin):
    # x: [B, H, T, D]; cos/sin: [T, D/2] or [B, 1, T, D/2]
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    if cos.dim() == 2:
        t = x.shape[2]
        cos = cos[:t].unsqueeze(0).unsqueeze(0)
        sin = sin[:t].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# ----------------------------- config -------------------------------------
@dataclass
class ModelConfigV2:
    vocab_size: int = VOCAB_SIZE
    max_enc_len: int = 2048
    max_dec_len: int = 256
    d_model: int = 512
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    n_heads: int = 8
    head_dim: int = 64
    ffn_dim: int = 1536
    rope_base: float = 10000.0
    dropout: float = 0.10
    tie_word_embeddings: bool = True


CONFIGS = {
    "v2_base": ModelConfigV2(),
    "tiny": ModelConfigV2(d_model=128, n_enc_layers=2, n_dec_layers=2,
                          n_heads=4, head_dim=32, ffn_dim=256),
}


# ------------------------- structural embedding ---------------------------
class TokenStructEmbedding(nn.Module):
    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.role = nn.Embedding(N_ROLE, cfg.d_model)
        self.wpos = nn.Embedding(N_WPOS, cfg.d_model)
        self.cpos = nn.Embedding(N_CPOS, cfg.d_model)
        self.rcpos = nn.Embedding(N_RCPOS, cfg.d_model)
        nn.init.normal_(self.tok.weight, std=0.02)
        for e in (self.role, self.wpos, self.cpos, self.rcpos):
            nn.init.normal_(e.weight, std=0.01)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, ids, role, wpos, cpos, rcpos):
        x = (self.tok(ids) + self.role(role) + self.wpos(wpos)
             + self.cpos(cpos) + self.rcpos(rcpos))
        return self.drop(x)


# ----------------------------- attention ----------------------------------
class SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE; causal for decoder, bidir for encoder."""

    def __init__(self, cfg: ModelConfigV2, causal: bool):
        super().__init__()
        self.H = cfg.n_heads
        self.D = cfg.head_dim
        self.causal = causal
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop_p = cfg.dropout

    def _split(self, t, b, t_len):
        return t.view(b, t_len, self.H, self.D).transpose(1, 2)

    def forward(self, x, rope_cos, rope_sin, attn_mask=None, self_kv=None):
        """x: [B,T,C]. attn_mask: additive [B,1,1,S] or broadcastable, None for causal-only.
        self_kv: optional (k,v) each [B,H,S_past,D]; returns (out, new_kv)."""
        b, t, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = _apply_rope(self._split(q, b, t), rope_cos, rope_sin)
        k_new = _apply_rope(self._split(k, b, t), rope_cos, rope_sin)
        v_new = self._split(v, b, t)
        if self_kv is not None:
            kp, vp = self_kv
            k = torch.cat([kp, k_new], dim=2)
            v = torch.cat([vp, v_new], dim=2)
        else:
            k, v = k_new, v_new
        if attn_mask is not None and attn_mask.is_floating_point() and attn_mask.dtype != q.dtype:
            attn_mask = attn_mask.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.drop_p if self.training else 0.0,
            is_causal=self.causal and self_kv is None and attn_mask is None)

        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.o(out), (k, v)


class CrossAttention(nn.Module):
    """Decoder cross-attention: Q from decoder x (no RoPE); K/V from encoder memory."""

    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.H = cfg.n_heads
        self.D = cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.kv_proj = nn.Linear(cfg.d_model, 2 * cfg.d_model, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop_p = cfg.dropout

    def forward(self, x, ck, cv, enc_pad_add):
        """x: [B,Td,C]; ck/cv: [B,H,Te,D]; enc_pad_add: [B,1,1,Te] additive."""
        b, td, _ = x.shape
        q = self.q_proj(x).view(b, td, self.H, self.D).transpose(1, 2)
        k, v = ck, cv
        if enc_pad_add is not None and enc_pad_add.is_floating_point() and enc_pad_add.dtype != q.dtype:
            enc_pad_add = enc_pad_add.to(q.dtype)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=enc_pad_add,
            dropout_p=self.drop_p if self.training else 0.0, is_causal=False)
        out = out.transpose(1, 2).reshape(b, td, -1)
        return self.o(out)


# ----------------------------- blocks -------------------------------------
class EncLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = SelfAttention(cfg, causal=False)
        self.n2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, enc_mask):
        a, _ = self.attn(self.n1(x), cos, sin, attn_mask=enc_mask)
        x = x + self.drop(a)
        x = x + self.drop(self.ffn(self.n2(x)))
        return x


class DecLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.self_attn = SelfAttention(cfg, causal=True)
        self.n2 = RMSNorm(cfg.d_model)
        self.cross_attn = CrossAttention(cfg)
        self.n3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_dim)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cross_kv, enc_pad_add, self_kv=None,
                self_mask=None):
        a, new_self_kv = self.self_attn(self.n1(x), cos, sin, attn_mask=self_mask,
                                        self_kv=self_kv)
        x = x + self.drop(a)
        x = x + self.drop(self.cross_attn(self.n2(x), *cross_kv, enc_pad_add))
        x = x + self.drop(self.ffn(self.n3(x)))
        return x, new_self_kv


# ----------------------------- model --------------------------------------
class ModelV2(nn.Module):
    def __init__(self, cfg: ModelConfigV2):
        super().__init__()
        self.cfg = cfg
        self.emb = TokenStructEmbedding(cfg)
        max_len = max(cfg.max_enc_len, cfg.max_dec_len)
        cos, sin = _rope_table(max_len, cfg.head_dim, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.enc_layers = nn.ModuleList([EncLayer(cfg) for _ in range(cfg.n_enc_layers)])
        self.dec_layers = nn.ModuleList([DecLayer(cfg) for _ in range(cfg.n_dec_layers)])
        self.enc_norm = RMSNorm(cfg.d_model)
        self.dec_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.emb.tok.weight
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # ---- helpers ---------------------------------------------------------
    def _struct(self, ids, role, wpos, cpos, rcpos):
        return self.emb(ids, role, wpos, cpos, rcpos)

    def _pad_additive(self, pad_mask, dtype=torch.float32):
        # pad_mask: [B,T] bool True=valid -> additive [B,1,1,T] 0 / -inf
        return torch.zeros(pad_mask.shape[0], 1, 1, pad_mask.shape[1],
                           device=pad_mask.device, dtype=dtype).masked_fill(
            ~pad_mask[:, None, None, :], float("-inf"))

    # ---- public API ------------------------------------------------------
    def precompute_cross_kv(self, memory):
        """memory: [B_enc,T,C] -> tuple per dec layer of (ck,cv) [B,H,T,D]."""
        out = []
        for layer in self.dec_layers:
            kv = layer.cross_attn.kv_proj(memory)
            b, t, _ = memory.shape
            k, v = kv.chunk(2, dim=-1)
            k = k.view(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)
            v = v.view(b, t, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)
            out.append((k, v))
        return tuple(out)

    def encode(self, enc_ids, enc_role, enc_wpos, enc_cpos, enc_rcpos, enc_pad_mask):
        """-> (memory [B,T,C], cross_kv tuple)."""
        x = self._struct(enc_ids, enc_role, enc_wpos, enc_cpos, enc_rcpos)
        t = enc_ids.shape[1]
        cos_e = self.rope_cos[:t]; sin_e = self.rope_sin[:t]
        add = self._pad_additive(enc_pad_mask, dtype=x.dtype)
        for layer in self.enc_layers:
            x = layer(x, cos_e, sin_e, enc_mask=add)
        memory = self.enc_norm(x)
        return memory, self.precompute_cross_kv(memory)

    def decode(self, dec_ids, dec_role, dec_wpos, dec_cpos, dec_rcpos,
               cross_kv, enc_pad_mask, enc_idx=None, self_kv=None,
               self_kv_len=None, use_cache=False):
        """-> (logits [B,T,V], new_self_kv tuple per layer or None)."""
        b, td = dec_ids.shape
        if enc_idx is not None:
            # gather encoder states for each decoder item
            cross_kv_d = tuple((ck.index_select(0, enc_idx), cv.index_select(0, enc_idx))
                               for ck, cv in cross_kv)
            enc_pad_d = enc_pad_mask.index_select(0, enc_idx)
        else:
            cross_kv_d = cross_kv
            enc_pad_d = enc_pad_mask
        x = self._struct(dec_ids, dec_role, dec_wpos, dec_cpos, dec_rcpos)
        enc_pad_add = self._pad_additive(enc_pad_d, dtype=x.dtype)  # [B,1,1,Te]
        td = dec_ids.shape[1]
        b = dec_ids.shape[0]
        if self_kv is not None:
            # per-row absolute RoPE positions: true_len_i + arange(td)
            pos = self_kv_len[:, None].long() + torch.arange(
                td, device=dec_ids.device)[None, :]
            cos_d = self.rope_cos[pos][:, None]   # [B,1,td,D/2]
            sin_d = self.rope_sin[pos][:, None]
            # mask: real past cols (< len_i, contiguous) + causal new block;
            # pad cols (len_i .. Tpast-1) blocked
            Tpast = self_kv[0][0].shape[2]
            ar_p = torch.arange(Tpast, device=dec_ids.device)
            past_ok = (ar_p[None, :] < self_kv_len[:, None])          # [B,Tpast]
            ii = torch.arange(td, device=dec_ids.device)
            new_ok = (ii[:, None] - ii[None, :]) >= 0                  # [td,td]
            neg = float("-inf")
            self_mask = torch.full((b, 1, td, Tpast + td), neg,
                                   device=dec_ids.device, dtype=x.dtype)
            self_mask[:, :, :, :Tpast] = torch.where(
                past_ok[:, None, None, :], 0.0, neg).to(x.dtype)
            self_mask[:, :, :, Tpast:] = torch.where(
                new_ok[None, None], 0.0, neg).to(x.dtype)
        else:
            cos_d = self.rope_cos[:td]
            sin_d = self.rope_sin[:td]
            self_mask = None
        new_self_kv = [] if use_cache else None
        kv_in = self_kv
        for i, layer in enumerate(self.dec_layers):
            layer_kv = kv_in[i] if kv_in is not None else None
            x, new_kv = layer(x, cos_d, sin_d, cross_kv_d[i], enc_pad_add,
                              self_kv=layer_kv, self_mask=self_mask)
            if use_cache:
                new_self_kv.append(new_kv)
        x = self.dec_norm(x)
        logits = self.lm_head(x)
        return logits, (tuple(new_self_kv) if use_cache else None)

    def forward(self, enc_ids, enc_role, enc_wpos, enc_cpos, enc_rcpos,
                enc_pad_mask, dec_ids, dec_role, dec_wpos, dec_cpos, dec_rcpos,
                dec_targets=None, dec_weights=None, enc_idx=None):
        """Training convenience: encode once per machine, decode all queries."""
        memory, cross_kv = self.encode(enc_ids, enc_role, enc_wpos, enc_cpos,
                                       enc_rcpos, enc_pad_mask)
        logits, _ = self.decode(dec_ids, dec_role, dec_wpos, dec_cpos, dec_rcpos,
                                cross_kv, enc_pad_mask, enc_idx=enc_idx,
                                use_cache=False)
        return logits
