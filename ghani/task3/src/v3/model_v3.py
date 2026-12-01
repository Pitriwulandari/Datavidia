"""v3 Pure Encoder model — FAQ#18 counters + packed multi-query slot heads.

Compliant with Day-2 committee rules (encoder-only, single forward pass, no string post-processing).
Single forward pass -> per-slot char logits [N,K,22,27] + mix logits [N,K].
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from featurizer_v3 import (VOCAB_SIZE, OUT_VOCAB, EOS_ID, MAX_OUT_SLOTS,
                           N_CLASSES, N_SHIFT, N_VSHIFT, N_DLEN, N_REL,
                           N_DIFF, N_PHON, MAX_WLEN, MAX_WPOS, MAX_CPOS,
                           MAX_RCPOS, MAX_ROPE, PAD, BOS, S, W, M, E, Q, SLOT,
                           CHAR_PHON_LUT)

PHON_LUT = torch.from_numpy(CHAR_PHON_LUT.astype("float32"))  # [34,17]


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


class SwiGLU(nn.Module):
    def __init__(self, d, mult=8 / 3):
        super().__init__()
        h = int(d * mult) // 64 * 64
        self.fc1 = nn.Linear(d, h * 2, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.fc1(x).chunk(2, -1)
        return self.fc2(F.silu(a) * b)


def _rope_tables(d, max_pos, device):
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2, device=device).float() / d))
    t = torch.arange(max_pos, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()  # [P, d/2]


def _apply_rope(x, cos, sin, pos):
    """x [B,H,T,Dh]; pos [B,T] int -> per-token RoPE."""
    B, H, T, Dh = x.shape
    c = cos[pos].unsqueeze(1)          # [B,1,T,Dh/2]
    s = sin[pos].unsqueeze(1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    out = torch.stack((o1, o2), -1).flatten(-2)
    return out


class Attn(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.h = n_head
        self.dh = d // n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, pos, attn_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        if pos is not None:
            q = _apply_rope(q, cos, sin, pos)
            k = _apply_rope(k, cos, sin, pos)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ffn_mult=8 / 3, dropout=0.0):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attn(d, n_head)
        self.n2 = RMSNorm(d)
        self.ffn = SwiGLU(d, ffn_mult)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, pos, mask):
        x = x + self.drop(self.attn(self.n1(x), cos, sin, pos, mask))
        return x + self.drop(self.ffn(self.n2(x)))


def _block_mask(group_id, pad_mask):
    """group_id [B,T]: -1 pad, 0 support, 1..Q query blocks.
    support sees support; query m sees support+own block; pad sees self."""
    B, T = group_id.shape
    g = group_id
    sup_q = (g >= 0).unsqueeze(2) & (g == 0).unsqueeze(1)      # query=any real, key=support
    same = (g > 0).unsqueeze(2) & (g.unsqueeze(1) == g.unsqueeze(2))
    eye = torch.eye(T, dtype=torch.bool, device=g.device).unsqueeze(0)
    pad_self = (g < 0).unsqueeze(2) & eye
    m = (sup_q | same | pad_self) & pad_mask.unsqueeze(1).logical_not()
    return m.unsqueeze(1)            # [B,1,T,T] bool, True=allowed


class ModularCountEncoder(nn.Module):
    """cnt_word/cnt_char [B,T,20] -> Fourier-ish features -> 400 dims,
    + diff_flags 12 + phon_bitmask 17 -> Linear(429, d)."""

    def __init__(self, d):
        super().__init__()
        self.ps = (2, 3, 4, 5, 6, 7, 8)
        feat = 2 * (N_CLASSES + 8 * N_CLASSES + 4 * 5) + N_DIFF + N_PHON
        self.proj = nn.Linear(feat, d, bias=False)
        self.norm = RMSNorm(d)

    def _counter_feats(self, c):
        # c [B,T,20] float
        outs = []
        outs.append(1.0 - 2.0 * (c % 2))                    # p=2 -> 20
        for p in (3, 4, 5, 6):
            ang = 2 * math.pi * c / p
            outs += [torch.cos(ang), torch.sin(ang)]        # 2*20 each
        for p in (7, 8):
            ang = 2 * math.pi * c[..., :5] / p
            outs += [torch.cos(ang), torch.sin(ang)]        # 2*5 each
        return torch.cat(outs, -1)                          # 400

    def forward(self, cnt_word, cnt_char, dflags, phon_mask):
        f = torch.cat([self._counter_feats(cnt_word.float()),
                       self._counter_feats(cnt_char.float()),
                       dflags, phon_mask], -1)
        return self.norm(self.proj(f))


class SlotHead(nn.Module):
    """slot hidden [N,22,d] x K hyps -> 2 light blocks -> char logits + mix."""

    def __init__(self, d, n_head, K=4, n_blocks=2, dropout=0.0):
        super().__init__()
        self.K = K
        self.hyp = nn.Parameter(torch.randn(K, d) * 0.02)
        self.blocks = nn.ModuleList(
            [Block(d, n_head, dropout=dropout) for _ in range(n_blocks)])
        self.norm_out = RMSNorm(d)
        self.char_head = nn.Linear(d, OUT_VOCAB, bias=False)
        self.mix_head = nn.Linear(d, 1, bias=False)

    def forward(self, slot_h, cos, sin):
        # slot_h [N,22,d]
        N, L, D = slot_h.shape
        x = slot_h.unsqueeze(1) + self.hyp.view(1, self.K, 1, D)   # [N,K,22,d]
        x = x.reshape(N * self.K, L, D)
        pos = torch.arange(L, device=x.device).expand(N * self.K, L)
        mask = torch.ones(N * self.K, 1, L, L, dtype=torch.bool, device=x.device)
        for b in self.blocks:
            x = b(x, cos, sin, pos, mask)
        x = self.norm_out(x).reshape(N, self.K, L, D)
        logits = self.char_head(x)                              # [N,K,22,27]
        pooled = x.mean(2)                                      # [N,K,d]
        mix = self.mix_head(pooled).squeeze(-1)                   # [N,K]
        return logits, mix


class V3Model(nn.Module):
    def __init__(self, d_model=512, n_head=8, n_layers=8, K=4,
                 head_blocks=2, dropout=0.0, grad_checkpoint=False):
        super().__init__()
        assert MAX_ROPE >= 2048, "MAX_ROPE must be >= 2048"
        self.grad_checkpoint = grad_checkpoint
        self.d = d_model
        self.K = K
        self.drop = nn.Dropout(dropout)
        # 16 structural embeddings
        self.emb_tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_role = nn.Embedding(6, d_model)
        self.emb_wpos = nn.Embedding(MAX_WPOS, d_model)
        self.emb_cpos = nn.Embedding(MAX_CPOS, d_model)
        self.emb_rcpos = nn.Embedding(MAX_RCPOS, d_model)
        self.emb_wlen = nn.Embedding(MAX_WLEN, d_model)
        self.emb_af = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_ar = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_afc = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_alv = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_arp = nn.Embedding(N_REL, d_model)
        self.emb_fsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_rsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_rgsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_vsh = nn.Embedding(N_VSHIFT, d_model)
        self.emb_dlen = nn.Embedding(N_DLEN, d_model)
        self.count_enc = ModularCountEncoder(d_model)
        self.input_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, dropout=dropout)
             for _ in range(n_layers)])
        self.head_norm = RMSNorm(d_model)
        self.slot_head = SlotHead(d_model, n_head, K=K,
                                n_blocks=head_blocks, dropout=dropout)
        self.register_buffer("phon_lut", PHON_LUT, persistent=False)
        self._rope = {}

    def rope(self, device, dtype):
        key = (device, dtype)
        if key not in self._rope:
            self._rope[key] = _rope_tables(self.d // self.blocks[0].attn.h,
                                           MAX_ROPE, device)
        return self._rope[key]

    def embed(self, b):
        # b: dict of [B,T] int tensors
        e = (self.emb_tok(b["ids"]) + self.emb_role(b["role"])
             + self.emb_wpos(b["wpos"]) + self.emb_cpos(b["cpos"])
             + self.emb_rcpos(b["rcpos"]) + self.emb_wlen(b["wlen"])
             + self.emb_af(b["af"]) + self.emb_ar(b["ar"])
             + self.emb_afc(b["afc"]) + self.emb_alv(b["alv"])
             + self.emb_arp(b["arp"]) + self.emb_fsh(b["fsh"])
             + self.emb_rsh(b["rsh"]) + self.emb_rgsh(b["rgsh"])
             + self.emb_vsh(b["vsh"]) + self.emb_dlen(b["dlen"]))
        ids = b["ids"]
        phon = self.phon_lut[ids.clamp(0, VOCAB_SIZE - 1)]      # [B,T,17]
        cnt = self.count_enc(b["cnt_word"], b["cnt_char"],
                             b["dflags"], phon)
        return self.drop(self.input_norm(e + cnt))

    def forward(self, batch):
        """batch: dict with [B,T] feats + group_id [B,T] + slot_idx [N] +
        slot_batch [N]. Returns char_logits [N,K,22,27], mix [N,K], hidden."""
        x = self.embed(batch)
        cos, sin = self.rope(x.device, x.dtype)
        cos, sin = cos.to(x.dtype), sin.to(x.dtype)
        pos = batch["rope_pos"].clamp(0, MAX_ROPE - 1)
        mask = _block_mask(batch["group_id"], batch["pad_mask"])
        for blk in self.blocks:
            if self.training and self.grad_checkpoint:
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, cos, sin, pos, mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, pos, mask)
        h = self.head_norm(x)                                    # [B,T,d]
        B, T, D = h.shape
        si = batch["slot_idx"]                                   # [N]
        sb = batch["slot_batch"]                                 # [N]
        # gather 22 slot positions starting at si
        offs = torch.arange(MAX_OUT_SLOTS, device=h.device)
        idx = (si.unsqueeze(1) + offs).clamp(max=T - 1)          # [N,22]
        slot_h = h[sb.unsqueeze(1), idx]                         # [N,22,d]
        logits, mix = self.slot_head(slot_h, cos, sin)
        return logits, mix, h


def v3_loss(char_logits, mix_logits, y, yw, eps=0.01, warmup=0.0):
    """Mixture negative log-likelihood with label smoothing.

    char_logits [N,K,22,27]; mix_logits [N,K]; y [N,22] (26=EOS);
    yw [N,22] weights (1.0 letters+first EOS, 0.25 rest).
    Returns (loss, aux_dict)."""
    N, K, L, V = char_logits.shape
    logp = F.log_softmax(char_logits.float(), -1)                     # [N,K,22,27]
    tgt_lp = logp.gather(-1, y[:, None, :, None].clamp(0, V - 1)
                        .expand(-1, K, -1, 1)).squeeze(-1)           # [N,K,22]
    raw_seq_ll = (tgt_lp * yw[:, None, :]).sum(-1)                    # [N,K]
    denom = yw.sum(-1).clamp_min(1.0)                                 # [N]
    log_pi = F.log_softmax(mix_logits.float(), -1)                    # [N,K]
    L_mix = (-torch.logsumexp(log_pi + raw_seq_ll, dim=-1)
             / denom).mean()
    k_star = (log_pi + raw_seq_ll).argmax(dim=-1).detach()            # [N]
    win_lp = logp[torch.arange(N, device=y.device), k_star]           # [N,22,27]
    L_smooth = ((-win_lp.mean(-1) * yw).sum(-1) / denom).mean()
    L_warm = (-raw_seq_ll.mean(-1) / denom).mean()
    loss = (1.0 - eps) * L_mix + eps * L_smooth + warmup * L_warm
    pi = mix_logits.float().softmax(-1)
    ent = -(pi * pi.clamp_min(1e-9).log()).sum(-1).mean()
    return loss, {"mix_entropy": ent.detach(),
                  "seq_ll": (raw_seq_ll / denom[:, None]).mean().detach()}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


CONFIGS = {
    "v3_tiny": dict(d_model=64, n_head=4, n_layers=2, K=4, head_blocks=1,
                    dropout=0.0),
    "v3_base": dict(d_model=512, n_head=8, n_layers=12, K=4, head_blocks=2,
                    dropout=0.05),
    "v3_deep": dict(d_model=512, n_head=8, n_layers=14, K=4, head_blocks=2,
                    dropout=0.06),
}
