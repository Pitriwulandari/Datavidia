"""v3 FAQ#18 featurizer — pure-encoder packed sequence builder.

Token IDs: 0 PAD,1 BOS,2 S,3 W,4 M,5 E,6 Q,7 SLOT,8..33='a'..'z'.
OUT_VOCAB=27 (0..25 letters,26 EOS). MAX_OUT_SLOTS=22. N_CLASSES=20.
Roles: 0 ctrl,1 sup_in,2 sup_out,3 q_prefix_in,4 q_target_in,5 slot.
"""
import numpy as np

VOCAB_SIZE, OUT_VOCAB, EOS_ID, MAX_OUT_SLOTS = 34, 27, 26, 22
N_CLASSES, N_SHIFT, N_VSHIFT, N_DLEN, N_REL, N_DIFF, N_PHON = 20, 27, 6, 21, 25, 12, 17
MAX_WLEN, MAX_WPOS, MAX_CPOS, MAX_RCPOS, MAX_ROPE = 23, 16, 32, 16, 32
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

def _align(w, j):
    L = len(w)
    af = char_id(w[j]) if j < L else PAD
    ar = char_id(w[L - 1 - j]) if 0 <= L - 1 - j < L else PAD
    afc = char_id(w[0]) if L else PAD
    alv = char_id(w[-1]) if L else PAD
    return af, ar, afc, alv, min(j + 1, N_REL - 1)

def _cnt_prefix(w, n):
    """class-count vector of first n chars of w."""
    v = np.zeros(N_CLASSES, np.int64)
    for ch in w[:n]:
        v += VEC[char_id(ch)]
    return v

def _diff_flags(w, o):
    Lw, Lo = len(w), len(o)
    f = np.zeros(N_DIFF, np.float32)
    if Lo == 0:
        return f
    f[0] = float(Lo == Lw); f[1] = float(Lo > Lw); f[2] = float(Lo < Lw)
    f[3] = float(Lo % 2 == 0)
    f[4] = float(Lo > 1 and all(o[t] == o[Lo - 1 - t] for t in range(Lo)))
    vp = lambda s: "".join("V" if c in "aeiou" else "C" for c in s)
    f[5] = float(vp(o) == vp(w))
    f[6] = float(o[:min(Lo, Lw)] == w[:min(Lo, Lw)])
    f[7] = float({c for c in o if c in "aeiou"} == {c for c in w if c in "aeiou"})
    f[8] = float(any(o[t] == o[t - 1] for t in range(1, Lo)))
    f[9] = float(o[-1] in "aeiou")
    f[10] = float(Lw > 0 and o[0] == w[0])
    f[11] = float(Lw > 0 and o[-1] == w[-1])
    return f

# ---------------- sequence accumulator ----------------
class _Acc:
    KEYS = ["ids", "role", "wpos", "cpos", "rcpos", "wlen", "af", "ar",
            "afc", "alv", "arp", "fsh", "rsh", "rgsh", "vsh", "dlen"]

    def __init__(self):
        self.reset()

    def reset(self):
        for k in self.KEYS:
            setattr(self, k, [])
        self.cnt_word, self.cnt_char, self.dflags = [], [], []
        self.cnt = np.zeros(N_CLASSES, np.int64)

    def push(self, tok, role, wpos=0, cpos=0, rcpos=0, wlen=0,
             cw=None, cc=None, af=PAD, ar=PAD, afc=PAD, alv=PAD,
             arp=0, fsh=SENT, rsh=SENT, rgsh=SENT, vsh=VSENT, dlen=DSENT,
             df=None):
        self.ids.append(tok); self.role.append(role); self.wpos.append(wpos)
        self.cpos.append(cpos); self.rcpos.append(rcpos); self.wlen.append(wlen)
        self.cnt_word.append(cw.copy() if cw is not None else self.cnt.copy())
        self.cnt_char.append(cc.copy() if cc is not None else self.cnt.copy())
        self.af.append(af); self.ar.append(ar); self.afc.append(afc)
        self.alv.append(alv); self.arp.append(arp)
        self.fsh.append(fsh); self.rsh.append(rsh); self.rgsh.append(rgsh)
        self.vsh.append(vsh); self.dlen.append(dlen)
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
        wi = self._last_W()
        cw = self.cnt_word[wi].copy()          # counts before word k (incl space)
        base = cw + _cnt_prefix(w, Lw)         # + all letters of w_k
        self.push(M, 0, 0, 0, 0, min(Lw, MAX_WLEN - 1), cw=cw, cc=base)
        for j, oc in enumerate(o):
            tid = char_id(oc)
            npre = min(j, Lw)
            cc = cw + _cnt_prefix(w, npre)
            aw = w[j] if j < Lw else ""
            arw = w[Lw - 1 - j] if 0 <= Lw - 1 - j < Lw else ""
            af, arv, afc, alv, arp = _align(w, j)
            self.push(tid, 2, 0, min(j + 1, MAX_CPOS - 1),
                      min(Lo - j, MAX_RCPOS - 1), min(Lw, MAX_WLEN - 1),
                      cw=cw, cc=cc, af=af, ar=arv, afc=afc, alv=alv, arp=arp,
                      fsh=_shift(aw, oc), rsh=_shift(arw, oc),
                      rgsh=_shift(aw, oc), vsh=_vshift(aw, oc),
                      dlen=min(abs(Lo - Lw), DSENT),
                      df=_diff_flags(w, o))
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
            a.push(M, 0, 0, 0, 0, min(len(w), MAX_WLEN - 1), cw=a.cnt.copy(), cc=a.cnt.copy())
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
    a.push(M, 0, 0, 0, 0, min(len(last_w), MAX_WLEN - 1))
    # cnt_word of last word = counts before it (incl preceding space)
    cw = np.zeros(N_CLASSES, np.int64)
    for k in range(M_ - 1):
        cw += _cnt_prefix(iw[k], len(iw[k]))
        cw[0] += 1; cw[1] += 1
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
    Lw = len(last_w)
    for j in range(MAX_OUT_SLOTS):
        cc = cw + _cnt_prefix(last_w, min(j, Lw))
        af, arv, afc, alv, arp = _align(last_w, j)
        a.push(SLOT, 5, min(M_, MAX_WPOS - 1), min(j + 1, MAX_CPOS - 1), 0,
               min(Lw, MAX_WLEN - 1), cw=cw, cc=cc, af=af, ar=arv,
               afc=afc, alv=alv, arp=arp)
    return a.finalize(max_len), slot_start, y, yw


def pack_episode(support_rows, queries, max_len=1664):
    """support_rows: [(inp,outp)]; queries: [(inp, target_out_or_None)].

    Returns (acc, slot_infos) where slot_infos=[(slot_start,y,yw)]."""
    a = _Acc(); a.ctrl(BOS)
    for inp, outp in support_rows:
        d = encode_support_sentence(inp, outp, max_len=10 ** 9)
        _append(a, d)
        a.ctrl(E)                       # sentence separator
    sup_end = len(a.ids)                # group 0 = [0, sup_end)
    slot_infos = []
    q_ends = []
    for qi, (inp, tgt) in enumerate(queries):
        d, ss, y, yw = encode_query_block(inp, tgt, max_len=10 ** 9)
        off = len(a.ids)
        _append(a, d)
        slot_infos.append((off + ss, y, yw))
        q_ends.append(len(a.ids))
    # group_id: 0 support, 1..Q queries; rope_pos resets per group
    group_id = np.zeros(len(a.ids), np.int64)
    rope_pos = np.zeros(len(a.ids), np.int64)
    start = 0
    for gi, end in enumerate([sup_end] + q_ends):
        group_id[start:end] = gi
        rope_pos[start:end] = np.arange(end - start)
        start = end
    meta = {"sup_end": sup_end, "q_ends": q_ends, "group_id": group_id,
            "rope_pos": rope_pos}
    return a, slot_infos, meta


def _append(acc, d):
    n = d["valid_len"]
    for k in _Acc.KEYS:
        getattr(acc, k).extend(d[k][:n].tolist())
    acc.cnt_word.extend(d["cnt_word"][:n].tolist())
    acc.cnt_char.extend(d["cnt_char"][:n].tolist())
    acc.dflags.extend(d["dflags"][:n].tolist())
    acc.cnt = np.asarray(d["cnt_char"][n - 1], np.int64) if n else acc.cnt
