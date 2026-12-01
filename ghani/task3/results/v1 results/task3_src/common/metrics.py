"""Official Task-3 metrics + diagnostic breakdowns."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Sequence

VOWELS = set("aeiou")


def _norm(s: str) -> str:
    return s.strip()


def accuracy_at_2(
    y_true: Sequence[str], pred_1: Sequence[str], pred_2: Sequence[str]
) -> float:
    """Official metric: case-sensitive exact match after strip; empty preds count wrong."""
    n = len(y_true)
    assert n == len(pred_1) == len(pred_2)
    if n == 0:
        return 0.0
    hits = 0
    for y, p1, p2 in zip(y_true, pred_1, pred_2):
        y = _norm(y)
        p1 = _norm(p1)
        p2 = _norm(p2)
        if not y:
            continue
        if (p1 and y == p1) or (p2 and y == p2):
            hits += 1
    return hits / n


def accuracy_at_1(y_true: Sequence[str], pred_1: Sequence[str]) -> float:
    n = len(y_true)
    assert n == len(pred_1)
    if n == 0:
        return 0.0
    hits = sum(
        1
        for y, p in zip(y_true, pred_1)
        if _norm(y) and _norm(y) == _norm(p)
    )
    return hits / n


def composite_score(acc_t: float, acc_tr: float) -> float:
    return 0.9043 * acc_t + 0.0957 * acc_tr


def length_breakdown(
    y_true: Sequence[str],
    pred_1: Sequence[str],
    pred_2: Sequence[str],
    query_word_counts: Sequence[int],
) -> dict:
    """Acc@1/Acc@2 sliced by query sentence length: '1 word', '2-4 words', '5-7 words'."""
    buckets = {"1 word": [], "2-4 words": [], "5-7 words": [], "other": []}
    for y, p1, p2, m in zip(y_true, pred_1, pred_2, query_word_counts):
        if m == 1:
            b = "1 word"
        elif 2 <= m <= 4:
            b = "2-4 words"
        elif 5 <= m <= 7:
            b = "5-7 words"
        else:
            b = "other"
        buckets[b].append((y, p1, p2))
    out = {}
    for name, rows in buckets.items():
        if not rows:
            out[name] = {"n": 0, "acc1": None, "acc2": None}
            continue
        ys = [r[0] for r in rows]
        p1s = [r[1] for r in rows]
        p2s = [r[2] for r in rows]
        out[name] = {
            "n": len(rows),
            "acc1": accuracy_at_1(ys, p1s),
            "acc2": accuracy_at_2(ys, p1s, p2s),
        }
    return out


def classify_machine_family(support_pairs: Sequence[tuple[str, str]]) -> str:
    """Generic machine-family classifier from support pairs only (diagnostic slices)."""
    words_in, words_out = [], []
    for s_in, s_out in support_pairs:
        words_in.extend(s_in.split(" "))
        words_out.extend(s_out.split(" "))
    n = len(words_out)
    if n == 0:
        return "other"

    pal = sum(
        1
        for w, o in zip(words_in, words_out)
        if len(w) >= 1 and len(o) == 2 * len(w) - 1 and o == o[::-1]
    )
    if pal / n >= 0.90:
        return "palindrome_odd"

    if all(len(o) == len(w) for w, o in zip(words_in, words_out)):
        return "exact_same_len"

    end_n = sum(1 for o in words_out if o.endswith("n"))
    if end_n / n >= 0.95:
        deltas = [len(o) - len(w) for w, o in zip(words_in, words_out)]
        const_delta = len(set(deltas)) == 1 and deltas[0] >= 2
        vowel_n = sum(
            1 for o in words_out if len(o) >= 2 and o[-1] == "n" and o[-2] in VOWELS
        )
        if const_delta or vowel_n / n > 0.5:
            return "suffix_Vn"

    if sum(1 for o in words_out if o.endswith("a")) / n >= 0.95:
        return "suffix_Ca"

    if any(len(o) < len(w) for w, o in zip(words_in, words_out)):
        return "has_deletion"

    if sum(1 for w, o in zip(words_in, words_out) if o == w[::-1]) / n >= 0.05:
        return "exact_rev"

    syl = 0
    for o in words_out:
        if (len(o) >= 6 and o[:3] == o[3:6]) or (len(o) >= 4 and o[:2] == o[2:4]) or (
            len(o) >= 2 and o[0] == o[1]
        ):
            syl += 1
    if syl / n >= 0.50:
        return "syl_dup"

    return "other"


def evaluate_records(
    records: list[dict],
) -> dict:
    """Aggregate per-query records into a full metrics report.

    Each record must contain: 'family', 'm_words', 'y', 'p1', 'p2', 'bucket' ('T'/'TR').
    """
    out = {}
    for bucket_name, key in [("T", "T"), ("TR", "TR")]:
        rows = [r for r in records if r["bucket"] == key]
        if not rows:
            out[bucket_name] = {"n": 0}
            continue
        ys = [r["y"] for r in rows]
        p1s = [r["p1"] for r in rows]
        p2s = [r["p2"] for r in rows]
        mws = [r["m_words"] for r in rows]
        out[bucket_name] = {
            "n": len(rows),
            "acc1": accuracy_at_1(ys, p1s),
            "acc2": accuracy_at_2(ys, p1s, p2s),
            "by_query_len": length_breakdown(ys, p1s, p2s, mws),
            "by_family": _family_breakdown(rows),
        }
    acc_t = out["T"].get("acc2", 0.0)
    acc_tr = out["TR"].get("acc2", 0.0)
    out["composite"] = composite_score(acc_t, acc_tr) if out["T"].get("n") and out["TR"].get("n") else None
    return out


def _family_breakdown(rows: list[dict]) -> dict:
    fam_rows = defaultdict(list)
    for r in rows:
        fam_rows[r["family"]].append(r)
    out = {}
    for fam, rs in sorted(fam_rows.items()):
        ys = [r["y"] for r in rs]
        p1s = [r["p1"] for r in rs]
        p2s = [r["p2"] for r in rs]
        out[fam] = {
            "n": len(rs),
            "acc1": accuracy_at_1(ys, p1s),
            "acc2": accuracy_at_2(ys, p1s, p2s),
        }
    return out
