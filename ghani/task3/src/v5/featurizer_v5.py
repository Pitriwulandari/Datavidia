"""v3 FAQ#18 featurizer — pure-encoder packed sequence builder.

Token IDs: 0 PAD,1 BOS,2 S,3 W,4 M,5 E,6 Q,7 SLOT,8..33='a'..'z'.
OUT_VOCAB=27 (0..25 letters,26 EOS). MAX_OUT_SLOTS=22. N_CLASSES=20.
Roles: 0 ctrl,1 sup_in,2 sup_out,3 q_prefix_in,4 q_target_in,5 slot.
"""
import numpy as np

VOCAB_SIZE, OUT_VOCAB, EOS_ID, MAX_OUT_SLOTS = 34, 27, 26, 22
N_CLASSES, N_SHIFT, N_VSHIFT, N_DLEN, N_REL, N_DIFF, N_PHON = 20, 27, 6, 21, 25, 12, 17
MAX_WLEN, MAX_WPOS, MAX_CPOS, MAX_RCPOS, MAX_ROPE = 23, 16, 32, 16, 2048
PAD, BOS, S, W, M, E, Q, SLOT = 0, 1, 2, 3, 4, 5, 6, 7
SENT = N_SHIFT - 1   # shift sentinel 26
VSENT = N_VSHIFT - 1 # vowel-shift sentinel 5
DSENT = N_DLEN - 1   # delta_len sentinel 20

A2I = {c: 8 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
I2A = {v: k for k, v in A2I.items()}
# output-vocab ids: 0..25 = 'a'..'z', 26 = EOS
OA2I = {c: i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz")}
OI2A = {v: k for k, v in OA2I.items()}

def char_id(c):
    return A2I.get(c, PAD)

# ---------- phonological class LUT [34,20] ----------
def _sets():
    return [set("aeiou"), set("iu"), set("eo"), set("a"), set("ei"), set("ou"),
            set("ptkbdgmnlrshwy"), set("ptkbdg"), set("ptk"), set("bdg"),
            set("mn"), set("lr"), set("sh"), set("wy"), set("pbmw"),
            set("tdnslr"), set("kghy")]

def _build_luts():
    lut = np.zeros((VOCAB_SIZE, N_CLASSES), np.int16)
    pm = np.zeros((VOCAB_SIZE, N_PHON), np.int16)
    ss = _sets()
    for c, i in A2I.items():
        lut[i, 1] = 1; lut[i, 2] = 1
        for k in range(3, N_CLASSES):
            if c in ss[k - 3]:
                lut[i, k] = 1; pm[i, k - 3] = 1
    return lut, pm

CHAR_CLASS_LUT, CHAR_PHON_LUT = _build_luts()
VEC = {i: CHAR_CLASS_LUT[i].astype(np.int64) for i in range(VOCAB_SIZE)}

def _shift(a, b):
    return (A2I[b] - A2I[a]) % 26 if a in A2I and b in A2I else SENT

def _vshift(a, b):
    if a in "aeiou" and b in "aeiou":
        return ("aeiou".index(b) - "aeiou".index(a)) % 5
    return VSENT

def _first_cons(w):
    return next((c for c in w if c not in "aeiou"), "")


def _last_vowel(w):
    return next((c for c in reversed(w) if c in "aeiou"), "")


def _align(w, j):
    """7 local-window align channels + rel pos (filled on support o_k[j] and
    query SLOT_j identically; 0 elsewhere)."""
    L = len(w)
    af = char_id(w[j]) if j < L else PAD
    ar = char_id(w[L - 1 - j]) if 0 <= L - 1 - j < L else PAD
    am1 = char_id(w[j - 1]) if 0 <= j - 1 < L else PAD
    am2 = char_id(w[j - 2]) if 0 <= j - 2 < L else PAD
    ap1 = char_id(w[j + 1]) if j + 1 < L else PAD
    fc = _first_cons(w)
    lv = _last_vowel(w)
    afc = char_id(fc) if fc else PAD
    alv = char_id(lv) if lv else PAD
    arp = max(-10, min(13, j - L)) + 11      # 1..24; 0 reserved non-output
    return af, ar, am1, am2, ap1, afc, alv, arp

def _prefix_counts(w):
    """[L+1,20] cumulative class counts; row n = count of first n chars."""
    L = len(w)
    pref = np.zeros((L + 1, N_CLASSES), np.int64)
    for i, ch in enumerate(w):
        pref[i + 1] = pref[i] + VEC[char_id(ch)]
    return pref


def _cnt_prefix(w, n):
    return _prefix_counts(w)[min(n, len(w))]

def _diff_flags(w, o, j):
    """12 per-position flags for support output char o[j] vs input word w."""
    Lw, Lo = len(w), len(o)
    f = np.zeros(N_DIFF, np.float32)
    oj = o[j] if j < Lo else ""
    delta = Lo - Lw
    f[0] = float(j < Lw and oj == w[j])                        # eq_fwd
    f[1] = float(0 <= Lw - 1 - j < Lw and oj == w[Lw - 1 - j])  # eq_rev
    f[2] = float(0 <= j - delta < Lw and oj == w[j - delta])    # eq_rgt
    f[3] = float(Lo > 0 and oj == o[Lo - 1 - j])                # eq_pal_char
    f[4] = float(oj in "aeiou")                                 # is_o_vowel
    f[5] = float(j < Lw and ((oj in "aeiou") == (w[j] in "aeiou")))
    f[6] = float(j >= Lw)                                       # is_suffix_pos
    fc = _first_cons(w)
    f[7] = float(bool(fc) and oj == fc)                         # eq_first_c
    lv = _last_vowel(w)
    f[8] = float(bool(lv) and oj == lv)                         # eq_last_v
    f[9] = float(Lw > 0 and oj == w[0])                         # eq_first_char
    f[10] = float(Lw > 0 and oj == w[-1])                       # eq_last_char
    f[11] = float(Lo > 1 and all(o[t] == o[Lo - 1 - t]
                                for t in range(Lo)))            # word_is_pal
    return f


def _m_flags(w, o):
    """dflags vector on support <M>: [eq_exact_copy, eq_exact_rev,
    Lo<Lw, Lo>Lw, 0..., word_is_pal]."""
    Lw, Lo = len(w), len(o)
    f = np.zeros(N_DIFF, np.float32)
    f[0] = float(o == w)
    f[1] = float(o == w[::-1])
    f[2] = float(Lo < Lw)
    f[3] = float(Lo > Lw)
    f[11] = float(Lo > 1 and o == o[::-1])
    return f


def _dlen_signed(Lo, Lw):
    return max(-6, min(13, Lo - Lw)) + 7     # 1..20; 0 = sentinel N/A

# ---------------- sequence accumulator ----------------
class _Acc:
    KEYS = ["ids", "role", "wpos", "cpos", "rcpos", "wlen",
            "af", "ar", "am1", "am2", "ap1", "afc", "alv", "arp",
            "fsh", "rsh", "rgsh", "m1sh", "m2sh", "p1sh", "vsh", "dlen"]

    def __init__(self):
        self.reset()

    def reset(self):
        for k in self.KEYS:
            setattr(self, k, [])
        self.cnt_word, self.cnt_char, self.dflags = [], [], []
        self.cnt = np.zeros(N_CLASSES, np.int64)

    def push(self, tok, role, wpos=0, cpos=0, rcpos=0, wlen=0,
             cw=None, cc=None, af=PAD, ar=PAD, am1=PAD, am2=PAD, ap1=PAD,
             afc=PAD, alv=PAD, arp=0, fsh=SENT, rsh=SENT, rgsh=SENT,
             m1sh=SENT, m2sh=SENT, p1sh=SENT, vsh=VSENT, dlen=0, df=None):
        self.ids.append(tok); self.role.append(role); self.wpos.append(wpos)
        self.cpos.append(cpos); self.rcpos.append(rcpos); self.wlen.append(wlen)
        self.cnt_word.append(cw.copy() if cw is not None else self.cnt.copy())
        self.cnt_char.append(cc.copy() if cc is not None else self.cnt.copy())
        for k, v in [("af", af), ("ar", ar), ("am1", am1), ("am2", am2),
                     ("ap1", ap1), ("afc", afc), ("alv", alv), ("arp", arp),
                     ("fsh", fsh), ("rsh", rsh), ("rgsh", rgsh),
                     ("m1sh", m1sh), ("m2sh", m2sh), ("p1sh", p1sh),
                     ("vsh", vsh), ("dlen", dlen)]:
            getattr(self, k).append(v)
        self.dflags.append(df if df is not None else np.zeros(N_DIFF, np.float32))

    def ctrl(self, tok):
        self.push(tok, 0)

    def word_in(self, w, k, role_in):
        """[W] + input chars. Returns index of [W]."""
        L = len(w)
        if k > 0:
            self.cnt[0] += 1; self.cnt[1] += 1      # space before word k
        cw = self.cnt.copy()
        wi = len(self.ids)
        self.push(W, 0, min(k + 1, MAX_WPOS - 1), 0, 0, min(L, MAX_WLEN - 1), cw=cw)
        cc = cw.copy()
        for j, ch in enumerate(w):
            tid = char_id(ch)
            if tid == PAD:
                continue
            self.push(tid, role_in, min(k + 1, MAX_WPOS - 1),
                      min(j + 1, MAX_CPOS - 1), min(L - j, MAX_RCPOS - 1),
                      min(L, MAX_WLEN - 1), cw=cw, cc=cc)
            cc = cc + VEC[tid]
        self.cnt = cc
        return wi

    def out_chars(self, w, o, k):
        """Support output: [M] then o_0..o_{Lo-1} chars (role 2)."""
        Lw, Lo = len(w), len(o)
        wp = min(k + 1, MAX_WPOS - 1)
        wi = self._last_W()
        cw = self.cnt_word[wi].copy()          # counts before word k (incl space)
        pref = _prefix_counts(w)               # O(L) once
        base = cw + pref[Lw]                   # + all letters of w_k
        dl = _dlen_signed(Lo, Lw)
        self.push(M, 0, wp, 0, 0, min(Lw, MAX_WLEN - 1),
                  cw=cw, cc=base, dlen=dl, df=_m_flags(w, o))
        delta = Lo - Lw
        for j, oc in enumerate(o):
            tid = char_id(oc)
            cc = cw + pref[min(j, Lw)]
            aw = w[j] if j < Lw else ""
            arw = w[Lw - 1 - j] if 0 <= Lw - 1 - j < Lw else ""
            rw = w[j - delta] if 0 <= j - delta < Lw else ""
            wj1 = w[j - 1] if 0 <= j - 1 < Lw else ""
            wj2 = w[j - 2] if 0 <= j - 2 < Lw else ""
            wj1p = w[j + 1] if j + 1 < Lw else ""
            af, arv, am1, am2, ap1, afc, alv, arp = _align(w, j)
            self.push(tid, 2, wp, min(j + 1, MAX_CPOS - 1), 0,
                      min(Lw, MAX_WLEN - 1),
                      cw=cw, cc=cc, af=af, ar=arv, am1=am1, am2=am2,
                      ap1=ap1, afc=afc, alv=alv, arp=arp,
                      fsh=_shift(aw, oc), rsh=_shift(arw, oc),
                      rgsh=_shift(rw, oc),
                      m1sh=_shift(wj1, oc), m2sh=_shift(wj2, oc),
                      p1sh=_shift(wj1p, oc),
                      vsh=_vshift(aw, oc),
                      dlen=dl, df=_diff_flags(w, o, j))
        self.cnt = base                          # output chars don't count

    def _last_W(self):
        for i in range(len(self.ids) - 1, -1, -1):
            if self.ids[i] == W:
                return i
        return 0

    def finalize(self, max_len):
        T = min(len(self.ids), max_len)
        d = {k: np.asarray(getattr(self, k)[:T]) for k in self.KEYS}
        d["cnt_word"] = np.stack(self.cnt_word[:T]).astype(np.int16)
        d["cnt_char"] = np.stack(self.cnt_char[:T]).astype(np.int16)
        d["dflags"] = (np.stack(self.dflags[:T]).astype(np.float32)
                       if self.dflags else np.zeros((T, N_DIFF), np.float32))
        d["valid_len"] = T
        return d


def encode_support_sentence(inp, outp, max_len=4096):
    """[S] + per-word ([W]w_k [M]o_k...) + [E]; word-aligned pairs."""
    a = _Acc(); a.ctrl(S)
    iw = inp.strip().split(" "); ow = outp.strip().split(" ") if outp.strip() else []
    for k, w in enumerate(iw):
        o = ow[k] if k < len(ow) else ""
        a.word_in(w, k, 1)
        if o:
            a.out_chars(w, o, k)
        else:
            a.push(M, 0, min(k + 1, MAX_WPOS - 1), 0, 0,
                   min(len(w), MAX_WLEN - 1), cw=a.cnt.copy(), cc=a.cnt.copy(),
                   dlen=_dlen_signed(0, len(w)), df=_m_flags(w, ""))
    a.ctrl(E)
    return a.finalize(max_len)


def encode_query_block(inp, target_out=None, max_len=4096):
    """[Q] + ([W]q_k)* + [M] + [SLOT]*22.

    Returns (feat_dict, slot_start, y[22], yw[22]). target_out: full output
    sentence (last word used) or None."""
    a = _Acc(); a.ctrl(Q)
    iw = inp.strip().split(" ")
    M_ = len(iw)
    for k, w in enumerate(iw):
        a.word_in(w, k, 4 if k == M_ - 1 else 3)
    last_w = iw[-1] if iw else ""
    # cnt_word/cc of last word (symmetric with support <M>)
    cw = np.zeros(N_CLASSES, np.int64)
    for k in range(M_ - 1):
        cw += _prefix_counts(iw[k])[-1]
        cw[0] += 1; cw[1] += 1
    pref_last = _prefix_counts(last_w)
    Lw_last = len(last_w)
    q_target_start = None
    q_target_len = 0
    if iw:
        # locate char span of last word: after its [W]
        w_indices = [i for i, t in enumerate(a.ids) if t == W]
        if w_indices:
            wi = w_indices[-1]
            q_target_start = wi + 1
            q_target_len = min(Lw_last, 10)
    a.push(M, 0, min(M_, MAX_WPOS - 1), 0, 0,
           min(Lw_last, MAX_WLEN - 1),
           cw=cw, cc=cw + pref_last[Lw_last])
    slot_start = len(a.ids)
    y = np.full(MAX_OUT_SLOTS, EOS_ID, np.int64)
    yw = np.full(MAX_OUT_SLOTS, 0.25, np.float32)
    ot = ""
    if target_out:
        ow = target_out.strip().split(" ")
        ot = ow[M_ - 1] if M_ - 1 < len(ow) else (ow[-1] if ow else "")
        for j, ch in enumerate(ot[:MAX_OUT_SLOTS]):
            y[j] = OA2I.get(ch, EOS_ID)
        L = len(ot)
        for j in range(min(L, MAX_OUT_SLOTS)):
            yw[j] = 1.0
        if L < MAX_OUT_SLOTS:
            yw[L] = 1.0
        for j in range(L + 1, MAX_OUT_SLOTS):
            yw[j] = 0.25
    for j in range(MAX_OUT_SLOTS):
        cc = cw + pref_last[min(j, Lw_last)]
        af, arv, am1, am2, ap1, afc, alv, arp = _align(last_w, j)
        a.push(SLOT, 5, min(M_, MAX_WPOS - 1), min(j + 1, MAX_CPOS - 1), 0,
               min(Lw_last, MAX_WLEN - 1), cw=cw, cc=cc,
               af=af, ar=arv, am1=am1, am2=am2, ap1=ap1,
               afc=afc, alv=alv, arp=arp)
    # y_len for aux length head
    ot_len = 0
    if target_out:
        ow = target_out.strip().split(" ")
        ot_len = len(ow[M_ - 1]) if M_ - 1 < len(ow) else (
            len(ow[-1]) if ow else 0)
    y_len = min(ot_len, MAX_OUT_SLOTS - 1) if target_out else 0
    return (a.finalize(max_len), slot_start, q_target_start,
            q_target_len, y, yw, y_len)


def pack_episode(support_rows, queries, max_len=1664):
    """support_rows: [(inp,outp)]; queries: [(inp, target_out_or_None)].

    Returns (acc, slot_infos) where slot_infos=[(slot_start,y,yw)]."""
    a = _Acc(); a.ctrl(BOS)
    for inp, outp in support_rows:
        d = encode_support_sentence(inp, outp, max_len=10 ** 9)
        _append(a, d)                   # encode_support_sentence already ends <E>
    sup_end = len(a.ids)                # group 0 = [0, sup_end)
    slot_infos = []
    q_ends = []
    for qi, (inp, tgt) in enumerate(queries):
        (d, ss, qts, qtl, y, yw, y_len) = encode_query_block(
            inp, tgt, max_len=10 ** 9)
        off = len(a.ids)
        _append(a, d)
        slot_infos.append((off + ss, off + qts if qts is not None else -1,
                           qtl, y, yw, y_len))
        q_ends.append(len(a.ids))
    # group_id: 0 support, 1..Q queries; rope_pos resets per group
    group_id = np.zeros(len(a.ids), np.int64)
    rope_pos = np.zeros(len(a.ids), np.int64)
    start = 0
    for gi, end in enumerate([sup_end] + q_ends):
        group_id[start:end] = gi
        if gi == 0:
            rope_pos[start:end] = np.arange(end - start)
        else:
            rope_pos[start:end] = sup_end + np.arange(end - start)
        start = end
    # support <M> token indices (max 64) for Support-Attending SlotHead
    sup_m_idx = [i for i in range(min(sup_end, len(a.ids)))
                 if a.ids[i] == M][:64]
    sup_m_idx = sup_m_idx + [-1] * (64 - len(sup_m_idx))
    meta = {"sup_end": sup_end, "q_ends": q_ends, "group_id": group_id,
            "rope_pos": rope_pos, "sup_m_idx": sup_m_idx}
    return a, slot_infos, meta



# ============================================================ v5 chain ==
def encode_query_chain(query_words, target_words=None, max_len=4096):
    """[Q] + concat_{k=0..M-1}([W] q_k [M] [SLOT]*22).

    query_words: list[str]; target_words: list[str]|None (len M).
    Returns (feat_dict, word_meta, q_m_positions)."""
    a = _Acc(); a.ctrl(Q)
    iw = [str(w) for w in query_words]
    M_ = len(iw)
    ow = ([str(w) for w in target_words]
          if target_words is not None else None)
    word_meta = []
    q_m_positions = []
    for k, w in enumerate(iw):
        is_final = (k == M_ - 1)
        role_in = 4 if is_final else 3
        cw = np.zeros(N_CLASSES, np.int64)
        for kk in range(k):
            cw += _prefix_counts(iw[kk])[-1]
            cw[0] += 1; cw[1] += 1
        Lw = len(w)
        pref = _prefix_counts(w)
        wi = a.word_in(w, k, role_in)
        qm_pos = len(a.ids)
        q_m_positions.append(qm_pos)
        a.push(M, 0, min(k + 1, MAX_WPOS - 1), 0, 0,
               min(Lw, MAX_WLEN - 1), cw=cw, cc=cw + pref[Lw])
        qin_pos = list(range(wi + 1, qm_pos))[:10]
        slot_pos = []
        y = np.full(MAX_OUT_SLOTS, EOS_ID, np.int64)
        yw = np.full(MAX_OUT_SLOTS, 0.25, np.float32)
        y_len = 0
        ot = ""
        if ow is not None and k < len(ow):
            ot = ow[k]
        if ot:
            for j, ch in enumerate(ot[:MAX_OUT_SLOTS]):
                y[j] = OA2I.get(ch, EOS_ID)
            L = len(ot)
            for j in range(min(L, MAX_OUT_SLOTS)):
                yw[j] = 1.0
            if L < MAX_OUT_SLOTS:
                yw[L] = 1.0
            y_len = min(L, MAX_OUT_SLOTS - 1)
        for j in range(MAX_OUT_SLOTS):
            slot_pos.append(len(a.ids))
            cc = cw + pref[min(j, Lw)]
            af, arv, am1, am2, ap1, afc, alv, arp = _align(w, j)
            a.push(SLOT, 5 if is_final else 6,
                   min(k + 1, MAX_WPOS - 1), min(j + 1, MAX_CPOS - 1), 0,
                   min(Lw, MAX_WLEN - 1), cw=cw, cc=cc,
                   af=af, ar=arv, am1=am1, am2=am2, ap1=ap1,
                   afc=afc, alv=alv, arp=arp)
        word_meta.append({
            "k": k, "slot_pos": slot_pos, "qin_pos": qin_pos,
            "qin_len": min(Lw, 10), "qm_pos": qm_pos,
            "is_final": is_final, "word_w": 2.0 if is_final else 1.0,
            "y": y, "yw": yw, "y_len": y_len})
    return a.finalize(max_len), word_meta, q_m_positions


def pack_episode_v5(support_rows, queries, profile_vec=None,
                    target_words=None, max_len=1920,
                    only_last_slot_meta=False, rng=None):
    """Pack support + query chains. Token seq IDENTICAL for
    only_last_slot_meta True/False. Queries never truncated; support
    sentences dropped from the END until the full chain fits max_len."""
    q_datas = []
    for qi, q in enumerate(queries):
        if isinstance(q, str):
            inp, tgt = q, None
        else:
            inp, tgt = q
        tw = None
        if target_words is not None and qi < len(target_words):
            tw = target_words[qi]
        elif tgt:
            tw = tgt.strip().split(" ") if tgt.strip() else None
        qin_words = inp.strip().split(" ")
        d, wm, qmpos = encode_query_chain(qin_words, tw, max_len=10 ** 9)
        q_datas.append((d, wm, qmpos))
    sup_rows = list(support_rows)
    while True:
        a = _Acc(); a.ctrl(BOS)
        for inp, outp in sup_rows:
            _append(a, encode_support_sentence(inp, outp,
                                               max_len=10 ** 9))
        for d, wm, qmpos in q_datas:
            _append(a, d)
        if len(a.ids) <= max_len or not sup_rows:
            break
        sup_rows = sup_rows[:-1]
    a = _Acc(); a.ctrl(BOS)
    for inp, outp in sup_rows:
        _append(a, encode_support_sentence(inp, outp, max_len=10 ** 9))
    sup_end = len(a.ids)
    word_records = []
    q_ends = []
    q_m_all = []
    for qi, (d, wm, qmpos) in enumerate(q_datas):
        off = len(a.ids)
        _append(a, d)
        q_ends.append(len(a.ids))
        q_m_all.append([(off + p) if p >= 0 else -1
                        for p in (list(qmpos) + [-1] * 8)[:8]])
        for wrec in wm:
            if only_last_slot_meta and not wrec["is_final"]:
                continue
            word_records.append({
                "query_idx": qi, "k": wrec["k"],
                "slot_start": off + wrec["slot_pos"][0],
                "qin_start": (off + wrec["qin_pos"][0]
                              if wrec["qin_pos"] else -1),
                "qin_len": wrec["qin_len"],
                "qm_pos": off + wrec["qm_pos"],
                "is_final": wrec["is_final"], "word_w": wrec["word_w"],
                "y": wrec["y"], "yw": wrec["yw"], "y_len": wrec["y_len"]})
    group_id = np.zeros(len(a.ids), np.int64)
    rope_pos = np.zeros(len(a.ids), np.int64)
    start = 0
    for gi, end in enumerate([sup_end] + q_ends):
        group_id[start:end] = gi
        rope_pos[start:end] = (np.arange(end - start) if gi == 0
                               else sup_end + np.arange(end - start))
        start = end
    sup_m_idx = [i for i in range(min(sup_end, len(a.ids)))
                 if a.ids[i] == M][:64]
    sup_m_idx = sup_m_idx + [-1] * (64 - len(sup_m_idx))
    meta = {"sup_end": sup_end, "q_ends": q_ends, "group_id": group_id,
            "rope_pos": rope_pos, "sup_m_idx": sup_m_idx,
            "q_m_pos": q_m_all, "n_support": len(sup_rows)}
    return a, word_records, meta


def _append(acc, d):
    n = d["valid_len"]
    for k in _Acc.KEYS:
        getattr(acc, k).extend(d[k][:n].tolist())
    acc.cnt_word.extend(d["cnt_word"][:n].tolist())
    acc.cnt_char.extend(d["cnt_char"][:n].tolist())
    acc.dflags.extend(d["dflags"][:n].tolist())
    acc.cnt = np.asarray(d["cnt_char"][n - 1], np.int64) if n else acc.cnt


# ============================================================ v4 profile ==
def _fwd_shift(a, b):
    return (ord(b) - ord(a)) % 26 if a in A2I and b in A2I else 26


def _dlen_bucket(dl):
    """(Lo-Lw) -> 5 buckets: <=-2, -1, 0, +1, >=+2."""
    if dl <= -2:
        return 0
    if dl == -1:
        return 1
    if dl == 0:
        return 2
    if dl == 1:
        return 3
    return 4


def _rev_bin(delta):
    """shift delta mod 26 -> 5 deterministic bins."""
    d = int(delta) % 26
    if d == 0:
        return 0
    if d <= 5:
        return 1
    if d <= 10:
        return 2
    if d <= 15:
        return 3
    return 4


# per-char-id -> tuple of class ids (precomputed, avoids nonzero per char)
_CHAR_CLASSES = [tuple(int(c) for c in np.nonzero(CHAR_CLASS_LUT[i])[0])
                 for i in range(VOCAB_SIZE)]

_VOWEL_LUT = np.zeros(VOCAB_SIZE, bool)
for _c in "aeiou":
    _VOWEL_LUT[A2I[_c]] = True


def _rev_bin_vec(delta):
    """vectorized _rev_bin: delta array -> bin array (0..4)."""
    d = np.asarray(delta, np.int64) % 26
    return np.where(d == 0, 0, np.minimum(4, (d + 4) // 5)).astype(np.int64)


_REV_BIN_LUT = np.array([0] + [1] * 5 + [2] * 5 + [3] * 5 + [4] * 10,
                        np.int64)


def compute_machine_profile(support_rows):
    """[612] float32 machine profile from SUPPORT pairs only (0 query leak).

    Layout:
      [0:100]    c_word[20,5]   repeated-word output purity keyed by
                                 (w, cnt_word[c] % p), p in (2,3,4,5,6)
      [100:200]  c_shift_v[20,5] vowel aligned-shift residue purity
      [200:300]  c_shift_c[20,5] consonant aligned-shift residue purity
      [300:312]  morph_stats[12]
      [312:412]  c_dlen[20,5]    dlen-bucket histogram per class
      [412:512]  c_shift_rev[20,5] reversed-align shift bins per class
      [512:612]  c_shift_rgt[20,5] right-align shift bins per class
    Vectorized via np.bincount; target < 15 ms/machine."""
    P_LIST = (2, 3, 4, 5, 6)

    word_occ = {}
    out_map = {}
    morph = {"same": 0, "long": 0, "short": 0, "dl": [], "copy": 0,
             "rev": 0, "pal": 0, "fwd": 0, "revf": 0, "rgt": 0, "tot": 0}
    occ_wid, occ_oid, occ_cnt = [], [], []
    v_sh, v_cnt, c_sh, c_cnt = [], [], [], []
    dl_cls, dl_bin, rv_cls, rv_bin, rg_cls, rg_bin = [], [], [], [], [], []
    wid_map, oid_map = {}, {}

    def _wid(w):
        v = wid_map.get(w)
        if v is None:
            v = len(wid_map); wid_map[w] = v
        return v

    def _oid(o):
        v = oid_map.get(o)
        if v is None:
            v = len(oid_map); oid_map[o] = v
        return v

    pcache, wci_cache, oci_cache = {}, {}, {}
    _vow_i = frozenset(A2I[c] for c in "aeiou")
    _rbl = _REV_BIN_LUT  # np.array size 26 -> bin 0..4

    def _pc(w):
        v = pcache.get(w)
        if v is None:
            v = _prefix_counts(w)
            pcache[w] = v
        return v

    def _wci(s, cache):
        t = cache.get(s)
        if t is None:
            t = tuple(A2I.get(ch, -1) for ch in s)
            cache[s] = t
        return t

    # flat per-position accumulators (expanded to numpy once at the end)
    al_pair, al_sh, al_vow, al_dl, al_ia = [], [], [], [], []
    rg_iw, rg_dl = [], []
    rv_iw, rv_dl = [], []

    for inp, outp in support_rows:
        iw = inp.strip().split(" ")
        ow = outp.strip().split(" ") if outp.strip() else []
        cnt = np.zeros(N_CLASSES, np.int64)
        cnts = []
        for k, w in enumerate(iw):
            if k > 0:
                cnt[0] += 1; cnt[1] += 1
            cnts.append(cnt.copy())
            cnt = cnt + _pc(w)[-1]
        for k, w in enumerate(iw):
            o = ow[k] if k < len(ow) else ""
            Lw, Lo = len(w), len(o)
            cw = cnts[k]
            word_occ.setdefault(w, []).append((o, cw))
            out_map.setdefault(w, set()).add(o)
            morph["tot"] += 1
            if Lo == Lw:
                morph["same"] += 1
            elif Lo > Lw:
                morph["long"] += 1
            else:
                morph["short"] += 1
            dl = Lo - Lw
            morph["dl"].append(dl)
            morph["copy"] += float(o == w)
            morph["rev"] += float(o == w[::-1])
            morph["pal"] += float(Lo > 1 and o == o[::-1])
            b_dl = dl + 2
            if b_dl < 0:
                b_dl = 0
            elif b_dl > 4:
                b_dl = 4
            n_j = Lw if Lw < Lo else Lo
            if n_j > 22:
                n_j = 22
            eq_f = eq_r = eq_g = 0
            cw_i = len(occ_cnt)
            occ_wid.append(_wid(w)); occ_oid.append(_oid(o))
            occ_cnt.append(cw)
            same_len = Lo == Lw
            wci = _wci(w, wci_cache)
            oci = _wci(o, oci_cache)
            for j in range(n_j):
                if w[j] == o[j]:
                    eq_f += 1
                ii = Lw - 1 - j
                if o[j] == w[ii]:
                    eq_r += 1
                ia, ib = wci[j], oci[j]
                if ia >= 0 and ib >= 0:
                    al_pair.append(cw_i)
                    al_sh.append((ib - ia) % 26)
                    al_vow.append(ia in _vow_i)
                    al_dl.append(b_dl)
                    al_ia.append(ia)
                oo = Lo - 1 - j
                iw2, io2 = wci[ii], oci[oo]
                if iw2 >= 0 and io2 >= 0:
                    rg_iw.append(iw2)
                    rg_dl.append((io2 - iw2) % 26)
                if same_len:
                    io3 = oci[j]
                    if iw2 >= 0 and io3 >= 0:
                        rv_iw.append(iw2)
                        rv_dl.append((io3 - iw2) % 26)
            o_l = min(Lo, 22)
            for j in range(o_l):
                jj = j - dl
                if 0 <= jj < Lw and o[j] == w[jj]:
                    eq_g += 1
            morph["fwd"] += eq_f
            morph["revf"] += eq_r
            morph["rgt"] += eq_g

    rep_wids = {wid_map[w] for w, v in word_occ.items() if len(v) >= 2}
    rep_idx = np.array([i for i, w in enumerate(occ_wid)
                        if w in rep_wids], dtype=np.int64)

    # ---------------- c_word [20,5] ----------------
    c_word = np.full((N_CLASSES, 5), 0.5, np.float64)
    if len(rep_idx):
        w_arr = np.asarray(occ_wid, np.int64)[rep_idx]
        o_arr = np.asarray(occ_oid, np.int64)[rep_idx]
        cnt_arr = np.stack([occ_cnt[i] for i in rep_idx])
        V = max(1, len(oid_map))
        nw = max(1, len(wid_map))
        K = 6 * nw + 6
        M = N_CLASSES * 5
        _P5 = np.asarray(P_LIST, np.int64)
        allg = np.stack(
            [w_arr * _P5[pi] + (cnt_arr[:, c] % _P5[pi])
             for c in range(N_CLASSES) for pi in range(5)])  # (100,nrep)
        keys = ((np.arange(M)[:, None] * K + allg) * V
                + o_arr[None, :])                            # (100,nrep)
        uk, ucnt = np.unique(keys, return_counts=True)
        mg = uk // V                                       # m*K + g
        ucnt = ucnt.astype(np.float64)
        n_mg = np.bincount(mg, weights=ucnt,
                           minlength=M * K).reshape(M, K)
        eq_mg = np.bincount(mg, weights=ucnt * (ucnt - 1) / 2,
                            minlength=M * K).reshape(M, K)
        tot_mg = n_mg * (n_mg - 1) / 2
        okm = tot_mg.sum(1) > 0
        c_word.ravel()[okm] = (eq_mg.sum(1)[okm]
                               / tot_mg.sum(1)[okm])

    # ---------------- aligned positions (vectorized post-pass) ----
    if al_sh:
        sh_arr = np.asarray(al_sh, np.int64)
        vow_arr = np.asarray(al_vow, bool)
        dl_arr = np.asarray(al_dl, np.int64)
        ia_arr = np.asarray(al_ia, np.int64)
        cw_pos = np.stack(occ_cnt)[np.asarray(al_pair, np.int64)]

        _P_ARR = np.asarray(P_LIST, np.int64)          # (5,)
        _RES_IDX = np.arange(6, dtype=np.int64)[None, None, :, None]
        _P_LEV = _P_ARR[None, :, None, None]            # (1,5,1,1)

        def _shift_purity(sh_v, cw_v):
            out = np.full((N_CLASSES, 5), 0.5, np.float64)
            tot = len(sh_v)
            if tot < 2:
                return out
            # res[c,pi] per position: cw_v[:,c] % p_
            res = cw_v[:, :, None] % _P_ARR[None, None, :]
            res = res.reshape(len(sh_v), N_CLASSES * 5)
            gid = np.arange(N_CLASSES * 5)[None, :] * 6
            key = ((gid + res) * 27 + sh_v[:, None]).ravel()
            bc = np.bincount(key, minlength=N_CLASSES * 5 * 6 * 27
                             ).reshape(N_CLASSES, 5, 6, 27)
            bc = bc * (_RES_IDX < _P_LEV)
            rowmax = bc.max(axis=3).sum(axis=2)         # (20,5)
            out[:, :] = rowmax / tot
            return out

        c_sv = _shift_purity(sh_arr[vow_arr], cw_pos[vow_arr])
        c_sc = _shift_purity(sh_arr[~vow_arr], cw_pos[~vow_arr])
    else:
        c_sv = np.full((N_CLASSES, 5), 0.5)
        c_sc = np.full((N_CLASSES, 5), 0.5)

    # ---------------- morph_stats [12] ----------------
    rep_words = {w for w, v in word_occ.items() if len(v) >= 2}
    ctx = sum(1 for w, outs in out_map.items()
              if len(word_occ[w]) >= 2 and len(outs) > 1)
    dl = morph["dl"]
    n = max(1, morph["tot"])
    ms = np.array([
        morph["same"] / n, morph["long"] / n, morph["short"] / n,
        (float(np.mean(dl)) / 10.0) if dl else 0.0,
        (float(np.std(dl)) / 10.0) if len(dl) > 1 else 0.0,
        morph["copy"] / n, morph["rev"] / n, morph["pal"] / n,
        morph["fwd"] / max(1, n * 4), morph["revf"] / max(1, n * 4),
        morph["rgt"] / max(1, n * 4),
        ctx / max(1, len(rep_words)),
    ], np.float32)

    # ---------------- +300 dims ----------------
    _BIN_ONEHOT = np.eye(5, dtype=np.float64)

    def _hist_from(ia_l, bin_l):
        out = np.full((N_CLASSES, 5), 0.2, np.float64)
        if not ia_l:
            return out
        ia_v = np.asarray(ia_l, np.int64)
        bn_v = np.asarray(bin_l, np.int64)
        memb = CHAR_CLASS_LUT[ia_v].astype(np.float64)   # (npos,20)
        oh = _BIN_ONEHOT[bn_v]                            # (npos,5)
        bc = memb.T @ oh                                 # (20,5)
        cnt = bc.sum(1)
        nz = cnt > 0
        out[nz] = bc[nz] / cnt[nz, None]
        return out

    dl_h = _hist_from(al_ia, al_dl)
    rg_h = _hist_from(rg_iw, [_rbl[d] for d in rg_dl])
    rv_h = _hist_from(rv_iw, [_rbl[d] for d in rv_dl])
    extra = np.concatenate([dl_h.ravel(), rv_h.ravel(),
                            rg_h.ravel()]).astype(np.float32)

    prof = np.concatenate([c_word.ravel().astype(np.float32),
                           c_sv.ravel().astype(np.float32),
                           c_sc.ravel().astype(np.float32), ms, extra])
    assert prof.shape == (612,), prof.shape
    prof = np.nan_to_num(prof, nan=0.0, posinf=2.0, neginf=-2.0)
    return np.clip(prof, -2.0, 2.0).astype(np.float32)
