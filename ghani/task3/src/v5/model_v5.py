"""v5_chain Pure Encoder — Support-Attending SlotHead + machine profile.

Day-2 compliant: encoder-only, is_causal=False everywhere, single forward
pass, no autoregressive loop, no string post-processing.

Groups:
  G1: tok+role+wpos+cpos+rcpos+wlen -> norm_g1
  G2: 7 local-align channels (shared emb_tok + per-channel Linear d->64,
      concat -> Linear ->d) + emb_arp -> norm_g2   (masked role in {2,5,6})
  G3: fsh/rsh/rgsh/m1sh/m2sh/p1sh/vsh/dlen sum -> norm_g3
      (masked role==2 or support <M>)
  G4: ModularCountEncoder + profile_proj injection on <BOS>/<M>/[SLOT]
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from featurizer_v5 import (VOCAB_SIZE, OUT_VOCAB, EOS_ID, MAX_OUT_SLOTS,
                           N_CLASSES, N_SHIFT, N_VSHIFT, N_DLEN, N_REL,
                           N_DIFF, N_PHON, MAX_WLEN, MAX_WPOS, MAX_CPOS,
                           MAX_RCPOS, MAX_ROPE, PAD, BOS, S, W, M, E, Q, SLOT,
                           CHAR_PHON_LUT)

PHON_LUT = torch.from_numpy(CHAR_PHON_LUT.astype("float32"))  # [34,17]
N_ALIGN = 7          # af,ar,am1,am2,ap1,afc,alv
def _d_sub(d):
    return max(32, d // 8)   # d_align_sub per spec
PROFILE_DIM = 612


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
    return f.cos(), f.sin()


def _apply_rope(x, cos, sin, pos):
    B, H, T, Dh = x.shape
    c = cos[pos].unsqueeze(1)
    s = sin[pos].unsqueeze(1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    o1 = x1 * c - x2 * s
    o2 = x1 * s + x2 * c
    return torch.stack((o1, o2), -1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, d, n_head, attn_dropout=0.0):
        super().__init__()
        self.h = n_head
        self.dh = d // n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.attn_drop = attn_dropout

    def forward(self, x, cos, sin, pos, attn_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, -1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        if pos is not None:
            q = _apply_rope(q, cos, sin, pos)
            k = _apply_rope(k, cos, sin, pos)
        dp = self.attn_drop if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=dp)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.o(y)


class Block(nn.Module):
    def __init__(self, d, n_head, ffn_mult=8 / 3, dropout=0.0,
                 attn_dropout=0.0):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = Attn(d, n_head, attn_dropout)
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
    sup_q = (g >= 0).unsqueeze(2) & (g == 0).unsqueeze(1)
    same = (g > 0).unsqueeze(2) & (g.unsqueeze(1) == g.unsqueeze(2))
    eye = torch.eye(T, dtype=torch.bool, device=g.device).unsqueeze(0)
    pad_self = (g < 0).unsqueeze(2) & eye
    m = (sup_q | same | pad_self) & pad_mask.unsqueeze(1).logical_not()
    return m.unsqueeze(1)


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
        outs = []
        outs.append(1.0 - 2.0 * (c % 2))
        for p in (3, 4, 5, 6):
            ang = 2 * math.pi * c / p
            outs += [torch.cos(ang), torch.sin(ang)]
        for p in (7, 8):
            ang = 2 * math.pi * c[..., :5] / p
            outs += [torch.cos(ang), torch.sin(ang)]
        return torch.cat(outs, -1)

    def forward(self, cnt_word, cnt_char, dflags, phon_mask):
        f = torch.cat([self._counter_feats(cnt_word.float()),
                       self._counter_feats(cnt_char.float()),
                       dflags, phon_mask], -1)
        return self.norm(self.proj(f))


class SlotHeadV5(nn.Module):
    """Support-attending slot head.

    For each query i and hypothesis k, builds a sequence of
    SEQ=104 positions: [22 slot hiddens | <=10 query-word tokens |
    8 query-chain <M> markers | 64 support <M> hiddens], runs 2
    bidirectional blocks, then reads the first 22 positions -> char
    logits, mix logits, length logits."""

    SLOT_N = MAX_OUT_SLOTS          # 22
    QIN_N = 10
    QM_N = 8
    SUP_N = 64
    SEQ = SLOT_N + QIN_N + QM_N + SUP_N  # 104

    def __init__(self, d, n_head, K=4, n_blocks=2, dropout=0.0,
                 attn_dropout=0.0):
        super().__init__()
        self.K = K
        self.hyp = nn.Parameter(torch.randn(K, d) * 0.02)
        self.blocks = nn.ModuleList(
            [Block(d, n_head, dropout=dropout, attn_dropout=attn_dropout)
             for _ in range(n_blocks)])
        self.norm_out = RMSNorm(d)
        self.char_head = nn.Linear(d, OUT_VOCAB, bias=False)
        self.mix_head = nn.Linear(d, 1, bias=False)
        self.len_head = nn.Linear(d, MAX_OUT_SLOTS, bias=False)  # 0..21

    def forward(self, slot_h, qin_h, qm_h, sup_h, qin_len, qm_valid,
                sup_m_valid, cos, sin):
        """slot_h [N,22,d]; qin_h [N,10,d]; qm_h [N,8,d];
        sup_h [N,64,d] (zero-padded); qin_len [N];
        qm_valid [N,8] bool; sup_m_valid [N,64] bool.
        Returns char_logits [N,K,22,27], mix [N,K], len_logits [N,K,22]."""
        N = slot_h.shape[0]
        K, S = self.K, self.SEQ
        device = slot_h.device
        x = torch.zeros(N * K, S, slot_h.shape[-1], device=device,
                        dtype=slot_h.dtype)
        # slots (positions 0..21) get hyp embedding
        sl = slot_h.unsqueeze(1).expand(N, K, self.SLOT_N, -1)
        sl = sl + self.hyp.view(1, K, 1, -1)
        x[:, :self.SLOT_N] = sl.reshape(N * K, self.SLOT_N, -1)
        # qin | qm | sup_m: same for all k
        base = torch.cat([qin_h, qm_h, sup_h], dim=1)  # [N,82,d]
        tail = self.QIN_N + self.QM_N + self.SUP_N
        x[:, self.SLOT_N:self.SLOT_N + tail] = \
            base.unsqueeze(1).expand(N, K, -1, -1).reshape(
                N * K, tail, -1)

        # attention mask: real positions attend real positions; pad self-only
        real = torch.zeros(N * K, S, dtype=torch.bool, device=device)
        real[:, :self.SLOT_N] = True
        qi = torch.arange(self.QIN_N, device=device)
        qok = qi.unsqueeze(0) < qin_len.view(N, 1)        # [N,10]
        qok = qok.unsqueeze(1).expand(N, K, self.QIN_N).reshape(N * K, -1)
        real[:, self.SLOT_N:self.SLOT_N + self.QIN_N] = qok
        qmv = qm_valid.unsqueeze(1).expand(N, K, self.QM_N) \
            .reshape(N * K, self.QM_N)
        real[:, self.SLOT_N + self.QIN_N:
             self.SLOT_N + self.QIN_N + self.QM_N] = qmv
        sm = sup_m_valid.unsqueeze(1).expand(N, K, self.SUP_N) \
            .reshape(N * K, self.SUP_N)
        real[:, self.SLOT_N + self.QIN_N + self.QM_N:] = sm
        eye = torch.eye(S, dtype=torch.bool, device=device).unsqueeze(0)
        allowed = (real.unsqueeze(2) & real.unsqueeze(1)) | eye
        mask = allowed.unsqueeze(1)                       # [NK,1,S,S]

        pos = torch.arange(S, device=device).expand(N * K, S)
        for blk in self.blocks:
            x = blk(x, cos, sin, pos, mask)
        x = self.norm_out(x)

        out = x[:, :self.SLOT_N].reshape(N, K, self.SLOT_N, -1)
        logits = self.char_head(out)                     # [N,K,22,27]
        pooled = out.mean(2)                              # [N,K,d]
        mix = self.mix_head(pooled).squeeze(-1)           # [N,K]
        len_logits = self.len_head(pooled)                # [N,K,21] classes
        return logits, mix, len_logits


class V5Model(nn.Module):
    def __init__(self, d_model=512, n_head=8, n_layers=12, K=4,
                 head_blocks=2, dropout=0.10, attn_dropout=0.05,
                 grad_checkpoint=False):
        super().__init__()
        assert MAX_ROPE >= 2048, "MAX_ROPE must be >= 2048"
        self.grad_checkpoint = grad_checkpoint
        self.d = d_model
        self.K = K
        self.drop = nn.Dropout(dropout)
        # G1 embeddings
        self.emb_tok = nn.Embedding(VOCAB_SIZE, d_model)
        self.emb_role = nn.Embedding(7, d_model)   # N_ROLES=7
        self.emb_wpos = nn.Embedding(MAX_WPOS, d_model)
        self.emb_cpos = nn.Embedding(MAX_CPOS, d_model)
        self.emb_rcpos = nn.Embedding(MAX_RCPOS, d_model)
        self.emb_wlen = nn.Embedding(MAX_WLEN, d_model)
        # G2: shared emb_tok for 7 align channels + per-channel proj
        dsub = _d_sub(d_model)
        self.dsub = dsub
        self.align_proj = nn.ModuleList(
            [nn.Linear(d_model, dsub, bias=False) for _ in range(N_ALIGN)])
        self.align_fuse = nn.Linear(N_ALIGN * dsub, d_model, bias=False)
        self.emb_arp = nn.Embedding(N_REL, d_model)
        # G3 shift/dlen embeddings
        self.emb_fsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_rsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_rgsh = nn.Embedding(N_SHIFT, d_model)
        self.emb_m1sh = nn.Embedding(N_SHIFT, d_model)
        self.emb_m2sh = nn.Embedding(N_SHIFT, d_model)
        self.emb_p1sh = nn.Embedding(N_SHIFT, d_model)
        self.emb_vsh = nn.Embedding(N_VSHIFT, d_model)
        self.emb_dlen = nn.Embedding(N_DLEN, d_model)
        # norms per group
        self.norm_g1 = RMSNorm(d_model)
        self.norm_g2 = RMSNorm(d_model)
        self.norm_g3 = RMSNorm(d_model)
        self.count_enc = ModularCountEncoder(d_model)
        self.norm_g4 = RMSNorm(d_model)
        self.profile_proj = nn.Linear(PROFILE_DIM, d_model, bias=False)
        self.profile_norm = RMSNorm(d_model)
        self.g_scale = nn.Parameter(torch.ones(4))
        self.input_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, dropout=dropout, attn_dropout=attn_dropout)
             for _ in range(n_layers)])
        self.head_norm = RMSNorm(d_model)
        self.slot_head = SlotHeadV5(d_model, n_head, K=K,
                                    n_blocks=head_blocks, dropout=dropout,
                                    attn_dropout=attn_dropout)
        self.register_buffer("phon_lut", PHON_LUT, persistent=False)
        self._rope = {}
        self._init_weights()

    # ---------------------------------------------------------- init ----
    def _init_weights(self):
        g = torch.Generator().manual_seed(0)
        def _n(m, std):
            if hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
                nn.init.normal_(m.weight, std=std, generator=g)
        aux = (self.emb_role, self.emb_wpos, self.emb_cpos,
               self.emb_rcpos, self.emb_wlen)
        for m in aux:
            nn.init.normal_(m.weight, std=0.01, generator=g)
        chan_embs = [self.emb_tok, self.emb_arp, self.emb_fsh, self.emb_rsh,
                     self.emb_rgsh, self.emb_m1sh, self.emb_m2sh,
                     self.emb_p1sh, self.emb_vsh, self.emb_dlen]
        for m in chan_embs:
            nn.init.normal_(m.weight, std=0.02, generator=g)
        n_blocks_total = len(self.blocks) + 2 * len(self.slot_head.blocks)
        scale = 0.02 / math.sqrt(2 * max(1, n_blocks_total))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                std = scale if m in (self._attn_os() | self._ffn_c2s()) \
                    else 0.02
                nn.init.normal_(m.weight, std=std, generator=g)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _attn_os(self):
        s = set()
        for blk in list(self.blocks) + list(self.slot_head.blocks):
            s.add(blk.attn.o)
        return s

    def _ffn_c2s(self):
        s = set()
        for blk in list(self.blocks) + list(self.slot_head.blocks):
            s.add(blk.ffn.fc2)
        return s

    # --------------------------------------------------------- embed ----
    def rope(self, device, dtype):
        key = (device, dtype)
        if key not in self._rope:
            self._rope[key] = _rope_tables(
                self.d // self.blocks[0].attn.h, MAX_ROPE, device)
        return self._rope[key]

    def embed(self, b):
        B, T = b["ids"].shape
        d = self.d
        # G1
        g1 = (self.emb_tok(b["ids"]) + self.emb_role(b["role"])
              + self.emb_wpos(b["wpos"]) + self.emb_cpos(b["cpos"])
              + self.emb_rcpos(b["rcpos"]) + self.emb_wlen(b["wlen"]))
        g1 = self.norm_g1(g1)
        # G2: 7 align channels via shared emb_tok -> per-channel Linear ->64
        ch = [self.align_proj[i](self.emb_tok(b[k]))
              for i, k in enumerate(
                  ("af", "ar", "am1", "am2", "ap1", "afc", "alv"))]
        g2 = self.align_fuse(torch.cat(ch, -1)) + self.emb_arp(b["arp"])
        g2 = self.norm_g2(g2)
        m_g2 = (b["role"] == 2) | (b["role"] == 5) | (b["role"] == 6)
        g2 = g2 * m_g2.unsqueeze(-1)
        # G3: shift/dlen embeddings; mask role==2 or support <M>
        g3 = (self.emb_fsh(b["fsh"]) + self.emb_rsh(b["rsh"])
              + self.emb_rgsh(b["rgsh"]) + self.emb_m1sh(b["m1sh"])
              + self.emb_m2sh(b["m2sh"]) + self.emb_p1sh(b["p1sh"])
              + self.emb_vsh(b["vsh"]) + self.emb_dlen(b["dlen"]))
        g3 = self.norm_g3(g3)
        is_sup_m = (b["ids"] == M) & (b["group_id"] == 0)
        m_g3 = (b["role"] == 2) | is_sup_m
        g3 = g3 * m_g3.unsqueeze(-1)
        # G4: count encoder + profile injection on BOS/M/SLOT
        ids = b["ids"]
        phon = self.phon_lut[ids.clamp(0, VOCAB_SIZE - 1)]
        cnt = self.count_enc(b["cnt_word"], b["cnt_char"], b["dflags"], phon)
        prof = self.profile_norm(self.profile_proj(b["machine_profile"]))
        inj = (ids == BOS) | (ids == M) | (ids == SLOT)
        g4 = self.norm_g4(cnt) + prof.unsqueeze(1) * inj.unsqueeze(-1)
        gs = self.g_scale
        e = (gs[0] * g1 + gs[1] * g2 + gs[2] * g3 + gs[3] * g4)
        e = self.input_norm(e)
        return self.drop(e)

    # ------------------------------------------------------- forward ----
    def forward(self, batch):
        """Returns char_logits [N,K,22,27], mix [N,K], len_logits [N,K,21],
        hidden h [B,T,d]."""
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
        h = self.head_norm(x)
        B, T, D = h.shape
        si = batch["slot_idx"]
        if si.numel() == 0:
            dev = h.device
            return (torch.zeros(0, self.K, MAX_OUT_SLOTS, OUT_VOCAB,
                                device=dev),
                    torch.zeros(0, self.K, device=dev),
                    torch.zeros(0, self.K, MAX_OUT_SLOTS, device=dev), h)
        sb = batch["slot_batch"]
        offs = torch.arange(MAX_OUT_SLOTS, device=h.device)
        idx = (si.unsqueeze(1) + offs).clamp(max=T - 1)
        slot_h = h[sb.unsqueeze(1), idx]                    # [N,22,d]

        # query-target-word hidden (<=10 tokens from qin_start)
        qs = batch["qin_start"].clamp(min=0)
        ql = batch["qin_len"].clamp(max=SlotHeadV5.QIN_N)
        qidx = (qs.unsqueeze(1)
                + torch.arange(SlotHeadV5.QIN_N, device=h.device))
        qidx = qidx.clamp(max=T - 1)
        qin_h = h[sb.unsqueeze(1), qidx]                    # [N,10,d]
        qok = (torch.arange(SlotHeadV5.QIN_N, device=h.device)
               .unsqueeze(0) < ql.unsqueeze(1))
        qin_h = qin_h * qok.unsqueeze(-1)

        # query-chain <M> markers (<=8 per query, shared across its words)
        qm = batch["q_m_idx"]                              # [N,8]
        qmv = batch["q_m_mask"]                            # [N,8] bool
        qmi = qm.clamp(min=0)
        qm_h = h[sb.unsqueeze(1), qmi]                      # [N,8,d]
        qm_h = qm_h * qmv.unsqueeze(-1)

        # support <M> hidden per machine -> per query via slot_batch
        mi = batch["sup_m_idx"]                             # [B,64]
        sm = batch["sup_m_mask"]                            # [B,64] bool
        valid_m = mi >= 0
        mids = mi.clamp(min=0)
        sup_h_m = h[torch.arange(B, device=h.device)
                   .unsqueeze(1), mids]                     # [B,64,d]
        sup_h_m = sup_h_m * valid_m.unsqueeze(-1)
        sup_h = sup_h_m[sb]                                 # [N,64,d]
        sup_m_valid = sm[sb]                                # [N,64]

        logits, mix, len_logits = self.slot_head(
            slot_h, qin_h, qm_h, sup_h, ql, qmv, sup_m_valid,
            cos, sin)
        return logits, mix, len_logits, h


def v5_loss(char_logits, mix_logits, len_logits, y, yw, y_len, word_w,
            is_final=None, eps=0.005, warmup=0.0, len_weight=0.15,
            bal_weight=0.02):
    """v4 mixture loss generalized to per-word weights (chain-of-slots)
    + aux length CE at posterior k_star + MoE load-balancing loss.

    word_w: [N] per-word weight (2.0 final / 1.0 intermediate).
    L_bal = sum(pi_bar * log(pi_bar * K)) on final-word pi (KL to uniform).
    """
    N, K, L, V = char_logits.shape
    ww = word_w.float().clamp_min(0.0)
    wsum = ww.sum().clamp_min(1.0)
    ar = torch.arange(N, device=y.device)
    logp = F.log_softmax(char_logits.float(), -1)
    tgt_lp = logp.gather(-1, y[:, None, :, None].clamp(0, V - 1)
                        .expand(-1, K, -1, 1)).squeeze(-1)
    raw_seq_ll = (tgt_lp * yw[:, None, :]).sum(-1)
    denom = yw.sum(-1).clamp_min(1.0)
    log_pi = F.log_softmax(mix_logits.float(), -1)
    l_mix_n = -torch.logsumexp(log_pi + raw_seq_ll, dim=-1) / denom
    L_mix = (ww * l_mix_n).sum() / wsum
    k_star = (log_pi + raw_seq_ll).argmax(dim=-1).detach()
    win_lp = logp[ar, k_star]
    l_sm_n = ((-win_lp.mean(-1) * yw).sum(-1) / denom)
    L_smooth = (ww * l_sm_n).sum() / wsum
    l_warm_n = (-raw_seq_ll.mean(-1) / denom)
    L_warm = (ww * l_warm_n).sum() / wsum
    loss_char = (1.0 - eps) * L_mix + eps * L_smooth + warmup * L_warm

    lp = len_logits[ar, k_star]                            # [N,22]
    tgt = y_len.clamp(0, len_logits.shape[-1] - 1)
    ce = F.cross_entropy(lp.float(), tgt, reduction="none")
    L_len = (ww * ce).sum() / wsum
    len_pred = lp.argmax(-1)
    len_acc = (((len_pred == tgt).float()) * ww).sum() / wsum

    pi = mix_logits.float().softmax(-1)
    ent = -(pi * pi.clamp_min(1e-9).log()).sum(-1)
    ent = (ww * ent).sum() / wsum

    if is_final is not None and bool(is_final.any()):
        pif = pi[is_final]
    else:
        pif = pi
    pi_bar = pif.mean(dim=0).clamp_min(1e-8)                # [K]
    L_bal = (pi_bar * torch.log(pi_bar * K)).sum()

    loss = loss_char + len_weight * L_len + bal_weight * L_bal
    return loss, {"mix_entropy": ent.detach(),
                  "seq_ll": (raw_seq_ll / denom[:, None]).mean().detach(),
                  "len_acc": len_acc.detach(),
                  "L_len": L_len.detach(),
                  "L_bal": L_bal.detach(),
                  "pi_bar": pi_bar.detach()}


def count_params(model):
    return sum(p.numel() for p in model.parameters())


CONFIGS = {
    "v5_tiny": dict(d_model=64, n_head=4, n_layers=2, K=4, head_blocks=1,
                    dropout=0.0, attn_dropout=0.0),
    "v5_medium": dict(d_model=384, n_head=6, n_layers=10, K=4, head_blocks=2,
                      dropout=0.05, attn_dropout=0.0),
    "v5_base": dict(d_model=512, n_head=8, n_layers=12, K=4, head_blocks=2,
                    dropout=0.05, attn_dropout=0.0),
    "v5_chain": dict(d_model=512, n_head=8, n_layers=14, K=4, head_blocks=2,
                     dropout=0.02, attn_dropout=0.0),
}
