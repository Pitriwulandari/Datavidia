"""32-token character-level tokenizer for Task-3.

Vocab layout (exactly 32 tokens):
    0 = <PAD>   1 = <BOS>   2 = <IN>    3 = <OUT>   4 = <END>
    5 = ' '     6..31 = 'a'..'z'
"""
from __future__ import annotations

from typing import Sequence

PAD_ID = 0
BOS_ID = 1
IN_ID = 2
OUT_ID = 3
END_ID = 4
SPACE_ID = 5

CONTROL_IDS = frozenset({PAD_ID, BOS_ID, IN_ID, OUT_ID, END_ID})

_ID_TO_CHAR = {i: chr(ord("a") + i - 6) for i in range(6, 32)}
_CHAR_TO_ID = {v: k for k, v in _ID_TO_CHAR.items()}
_CHAR_TO_ID[" "] = SPACE_ID

VOCAB_SIZE = 32

_ALLOWED_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz ")


def encode_text(text: str) -> list[int]:
    """Encode a-z + space into token ids. Raises ValueError on unknown chars."""
    ids = []
    for ch in text:
        if ch not in _ALLOWED_CHARS:
            raise ValueError(f"encode_text: illegal character {ch!r} in {text!r}")
        ids.append(_CHAR_TO_ID[ch])
    return ids


def decode_ids(ids: Sequence[int], stop_at_end: bool = True) -> str:
    """Decode token ids to text. Control tokens are skipped; optionally stop at <END>."""
    chars = []
    for i in ids:
        if stop_at_end and i == END_ID:
            break
        if i in CONTROL_IDS:
            continue
        ch = _ID_TO_CHAR.get(i)
        if ch is not None:
            chars.append(ch)
    return "".join(chars)


def encode_pair(inp: str, outp: str) -> list[int]:
    """[IN] inp [OUT] outp [END]"""
    return [IN_ID] + encode_text(inp) + [OUT_ID] + encode_text(outp) + [END_ID]


def encode_query_prefix(inp: str) -> list[int]:
    """[IN] inp [OUT] — used as the prompt prefix for query decoding."""
    return [IN_ID] + encode_text(inp) + [OUT_ID]


def encode_episode(
    support_pairs: Sequence[tuple[str, str]],
    query_inp: str | None = None,
) -> list[int]:
    """[BOS] + concat(encode_pair(s_in, s_out)) + optional query prefix."""
    ids = [BOS_ID]
    for s_in, s_out in support_pairs:
        ids.extend(encode_pair(s_in, s_out))
    if query_inp is not None:
        ids.extend(encode_query_prefix(query_inp))
    return ids
