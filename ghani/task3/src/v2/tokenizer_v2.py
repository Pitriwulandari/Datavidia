"""v2 word-interleaved tokenizer: vocab 32 + 4 causal structural features.

Vocab (exactly 32):
    0=<PAD> 1=<BOS> 2=<S> 3=<W> 4=<M> 5=<E> 6..31='a'..'z'
(No space token: <W>/<M> delimit words exactly.)

Sentence layout: [S] + concat_k([W] w_k [M] o_k) + [E]
Decoder target = ids[1:], weight[target t] = loss_weights[t+1].
"""
from __future__ import annotations

from typing import Sequence

PAD_ID = 0
BOS_ID = 1
S_ID = 2
W_ID = 3
M_ID = 4
E_ID = 5
LETTER_OFFSET = 6

VOCAB_SIZE = 32
CTRL_IDS = frozenset({PAD_ID, BOS_ID, S_ID, W_ID, M_ID, E_ID})

N_ROLE = 4
N_WPOS = 16
N_CPOS = 32
N_RCPOS = 16

_ID_TO_CHAR = {i: chr(ord("a") + i - LETTER_OFFSET) for i in range(LETTER_OFFSET, 32)}
_CHAR_TO_ID = {v: k for k, v in _ID_TO_CHAR.items()}
_ALLOWED = frozenset("abcdefghijklmnopqrstuvwxyz")


def encode_word(word: str) -> list[int]:
    ids = []
    for ch in word:
        if ch not in _ALLOWED:
            raise ValueError(f"encode_word: illegal char {ch!r} in {word!r}")
        ids.append(_CHAR_TO_ID[ch])
    return ids


def decode_word_ids(ids: Sequence[int], stop_at_ctrl: bool = True) -> str:
    chars = []
    for i in ids:
        if stop_at_ctrl and i in CTRL_IDS:
            break
        ch = _ID_TO_CHAR.get(i)
        if ch is not None:
            chars.append(ch)
    return "".join(chars)


def _struct_for_word(k: int, is_output: bool, j: int, wlen: int) -> tuple[int, int, int, int]:
    """(role, wpos, cpos, rcpos) for char j (0-indexed) of word k."""
    wpos = min(k + 1, N_WPOS - 1)
    cpos = min(j + 1, N_CPOS - 1)
    if is_output:
        rcpos = 0
        role = 2
    else:
        rcpos = min(wlen - j, N_RCPOS - 1)
        role = 1
    return role, wpos, cpos, rcpos


def encode_sentence_interleaved(inp: str, outp: str) -> dict:
    """Full sentence: ids + role/wpos/cpos/rcpos + loss_weights (aligned to ids)."""
    wi = inp.split(" ")
    wo = outp.split(" ")
    M = len(wi)
    assert M == len(wo), "input/output word count mismatch"
    ids: list[int] = [S_ID]
    role: list[int] = [0]
    wpos: list[int] = [0]
    cpos: list[int] = [0]
    rcpos: list[int] = [0]
    lw: list[float] = [0.0]

    for k in range(M):
        w_in, w_out = wi[k], wo[k]
        wpos_k = min(k + 1, N_WPOS - 1)
        # [W] w_k [M]
        ids.append(W_ID); role.append(0); wpos.append(wpos_k); cpos.append(0); rcpos.append(0)
        lw.append(0.0 if k == 0 else 1.0)
        for j, cid in enumerate(encode_word(w_in)):
            r, wp, cp, rp = _struct_for_word(k, False, j, len(w_in))
            ids.append(cid); role.append(r); wpos.append(wp); cpos.append(cp); rcpos.append(rp)
            lw.append(0.0)
        ids.append(M_ID); role.append(0); wpos.append(wpos_k); cpos.append(0); rcpos.append(0)
        lw.append(0.0)
        # o_k
        out_w = 2.5 if k == M - 1 else 1.0
        for j, cid in enumerate(encode_word(w_out)):
            r, wp, cp, rp = _struct_for_word(k, True, j, len(w_out))
            ids.append(cid); role.append(r); wpos.append(wp); cpos.append(cp); rcpos.append(rp)
            lw.append(out_w)
    ids.append(E_ID); role.append(0); wpos.append(0); cpos.append(0); rcpos.append(0)
    lw.append(2.5)
    return {"ids": ids, "role": role, "wpos": wpos, "cpos": cpos,
            "rcpos": rcpos, "loss_weights": lw}


def encode_support_block(support_pairs: Sequence[tuple[str, str]], add_bos: bool = True) -> dict:
    """[BOS] + concat(encode_sentence_interleaved(...)) for each support pair."""
    ids: list[int] = []
    role: list[int] = []
    wpos: list[int] = []
    cpos: list[int] = []
    rcpos: list[int] = []
    if add_bos:
        ids.append(BOS_ID); role.append(0); wpos.append(0); cpos.append(0); rcpos.append(0)
    for s_in, s_out in support_pairs:
        d = encode_sentence_interleaved(s_in, s_out)
        ids.extend(d["ids"]); role.extend(d["role"]); wpos.extend(d["wpos"])
        cpos.extend(d["cpos"]); rcpos.extend(d["rcpos"])
    return {"ids": ids, "role": role, "wpos": wpos, "cpos": cpos, "rcpos": rcpos}


def encode_query_word_prefix(w_k: str, word_idx: int, is_first_word: bool) -> dict:
    """Decoder prefix up to & incl. M_ID for word `word_idx` of a query.

    word_idx==0 -> [S,W]+w0+[M]; word_idx>0 -> [W]+w_k+[M] (W emitted once).
    Features identical to encode_sentence_interleaved layout.
    """
    ids: list[int] = []
    role: list[int] = []
    wpos: list[int] = []
    cpos: list[int] = []
    rcpos: list[int] = []
    wpos_k = min(word_idx + 1, N_WPOS - 1)
    if is_first_word:
        ids.append(S_ID); role.append(0); wpos.append(0); cpos.append(0); rcpos.append(0)
    ids.append(W_ID); role.append(0); wpos.append(wpos_k); cpos.append(0); rcpos.append(0)
    for j, cid in enumerate(encode_word(w_k)):
        r, wp, cp, rp = _struct_for_word(word_idx, False, j, len(w_k))
        ids.append(cid); role.append(r); wpos.append(wp); cpos.append(cp); rcpos.append(rp)
    ids.append(M_ID); role.append(0); wpos.append(wpos_k); cpos.append(0); rcpos.append(0)
    return {"ids": ids, "role": role, "wpos": wpos, "cpos": cpos, "rcpos": rcpos}
