"""Task-4 common infra unit tests — RLE parity/round-trip, PQ exactness,
submission validator. Run: python test_task4_common.py  (ALL must PASS)
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent                     # ghani/task4/src
for _p in [_SRC, _SRC / "common"]:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import rle as rle_mod                     # noqa: E402
from common import pq_metric as pq                    # noqa: E402
from common import submission as sub                  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


# ------------------------------------------------------------ kaggle ref
def _kaggle_encode_rle(mask: np.ndarray) -> list[int]:
    """Verbatim Kaggle loop from docs/TASK-4.md (reference implementation)."""
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    counts = []
    previous = 0
    run_length = 0
    for pixel in pixels:
        if pixel == previous:
            run_length += 1
        else:
            counts.append(run_length)
            run_length = 1
            previous = int(pixel)
    counts.append(run_length)
    return counts


def test_rle_parity():
    rng = np.random.RandomState(0)
    cases = {
        "all_zero_4x3": np.zeros((4, 3), bool),
        "all_one_4x3": np.ones((4, 3), bool),
        "checkerboard": (np.indices((7, 9)).sum(0) % 2).astype(bool),
        "nonsquare_rand": rng.rand(13, 29) > 0.5,
        "single_px": np.eye(5, dtype=bool),
        "stripes": np.tile([0, 1], (11, 40)).astype(bool),
        "empty_1x1": np.zeros((1, 1), bool),
        "full_1x1": np.ones((1, 1), bool),
    }
    ok = True
    det = []
    for name, m in cases.items():
        a = rle_mod.encode_rle(m)
        b = _kaggle_encode_rle(m)
        if a != b:
            ok = False
            det.append(f"{name}: len {len(a)} vs {len(b)}")
    # random fuzz on several shapes incl H != W
    for shape in [(1, 1), (2, 5), (5, 2), (16, 16), (31, 17), (64, 48)]:
        for _ in range(4):
            m = rng.rand(*shape) > rng.uniform(0.2, 0.8)
            if rle_mod.encode_rle(m) != _kaggle_encode_rle(m):
                ok = False; det.append(f"fuzz {shape}")
    check("T1 RLE encode bit-exact vs Kaggle loop", ok,
          "; ".join(det) or "all cases identical")


def test_rle_roundtrip():
    rng = np.random.RandomState(1)
    ok = True
    for shape in [(3, 7), (17, 11), (64, 64), (1, 40), (40, 1)]:
        for p in [0.0, 0.3, 0.7, 1.0]:
            m = rng.rand(*shape) > (1 - p) if p not in (0.0, 1.0) \
                else np.full(shape, p > 0.5)
            counts = rle_mod.encode_rle(m)
            seg = {"size": list(shape), "counts": counts}
            back = rle_mod.decode_rle(seg)
            if not np.array_equal(back, m > 0):
                ok = False
            # bare-counts + tuple forms
            back2 = rle_mod.decode_rle({"size": list(shape),
                                        "counts": counts})
            back3 = rle_mod.decode_rle((counts, list(shape)))
            if not (np.array_equal(back2, m > 0)
                    and np.array_equal(back3, m > 0)):
                ok = False
    check("T2 RLE round-trip decode(encode(m)) == m", ok)


def _mk_seg(cid, h, w, box=None, checker=False):
    if box is None:
        m = np.zeros((h, w), bool)
        m[h // 4:3 * h // 4, w // 4:3 * w // 4] = True
    else:
        y0, y1, x0, x1 = box
        m = np.zeros((h, w), bool)
        m[y0:y1, x0:x1] = True
    if checker:
        m = m & ((np.indices((h, w)).sum(0) % 2) == 0)
    return {"category_id": cid,
            "segmentation": {"size": [h, w],
                             "counts": rle_mod.encode_rle(m)}}


def test_pq_exact():
    H = W = 20
    det = []
    ok = True

    # 1) identical GT vs pred -> PQ = 1.0
    g = [("im1", (H, W), [_mk_seg(2, H, W, (2, 10, 2, 10))])]
    p = [("im1", (H, W), [_mk_seg(2, H, W, (2, 10, 2, 10))])]
    r = pq.pq_score(g, p)
    if abs(r["pq"] - 1.0) > 1e-9 or r["per_class"][2]["TP"] != 1:
        ok = False; det.append("identical")

    # 2) partial overlap IoU>0.5 -> TP, exact SQ/RQ/PQ math
    gm = np.zeros((H, W), bool); gm[2:12, 2:12] = True      # 100 px
    pm = np.zeros((H, W), bool); pm[3:13, 3:13] = True      # 100 px, inter 81
    gseg = [{"category_id": 3, "mask": gm}]
    pseg = [{"category_id": 3, "mask": pm}]
    iou = 81 / 119
    r = pq.pq_score([("a", (H, W), gseg)], [("a", (H, W), pseg)])
    pc = r["per_class"][3]
    exp_pq = iou / (1 + 0.0)          # TP=1 FP=FN=0
    if pc["TP"] != 1 or abs(pc["PQ"] - exp_pq) > 1e-9 \
            or abs(pc["SQ"] - iou) > 1e-9 or abs(pc["RQ"] - 1.0) > 1e-9:
        ok = False; det.append(f"partial iou={iou:.4f} PQ={pc['PQ']:.4f}")

    # 3) IoU <= 0.5 -> 1 FP + 1 FN -> PQ = 0.0 for that class
    gm2 = np.zeros((H, W), bool); gm2[0:10, 0:10] = True    # 100
    pm2 = np.zeros((H, W), bool); pm2[5:15, 5:15] = True    # inter 25 -> .2
    r = pq.pq_score([("b", (H, W), [{"category_id": 4, "mask": gm2}])],
                    [("b", (H, W), [{"category_id": 4, "mask": pm2}])])
    pc = r["per_class"][4]
    if pc["TP"] != 0 or pc["FP"] != 1 or pc["FN"] != 1 \
            or abs(pc["PQ"]) > 1e-9:
        ok = False; det.append(f"iou<=0.5 TP={pc['TP']} FP={pc['FP']} "
                               f"FN={pc['FN']} PQ={pc['PQ']}")

    # 4) extra FP-only class penalizes mean: image has GT cat2 + pred cat2
    #    (matched) + pred cat3 (unmatched) -> mean over {2,3}
    g_ok = _mk_seg(2, H, W, (0, 10, 0, 10))
    p_ok = _mk_seg(2, H, W, (0, 10, 0, 10))
    p_fp = _mk_seg(3, H, W, (15, 20, 15, 20))
    r = pq.pq_score([("c", (H, W), [g_ok])],
                    [("c", (H, W), [p_ok, p_fp])])
    # cat2 PQ=1.0, cat3 PQ=0.0 -> mean = 0.5
    if abs(r["pq"] - 0.5) > 1e-9:
        ok = False; det.append(f"fp-penalty pq={r['pq']:.4f} "
                               f"present={r['classes_present']}")

    # 5) empty-empty class = 1.0 and excluded from mean when other class
    #    present: GT has cat1 only, pred has cat1 only -> classes present {1}
    r = pq.pq_score([("d", (H, W), [_mk_seg(1, H, W, (0, 5, 0, 5))])],
                    [("d", (H, W), [_mk_seg(1, H, W, (0, 5, 0, 5))])])
    pc1 = r["per_class"][1]
    if abs(r["pq"] - 1.0) > 1e-9 or pc1["PQ"] != 1.0 \
            or r["per_class"][4]["PQ"] != 1.0:
        ok = False; det.append(f"empty-empty {r['pq']}")

    # 6) two GT same class, one matched one missed -> FN counted
    g1 = _mk_seg(2, H, W, (0, 8, 0, 8)); g2 = _mk_seg(2, H, W, (12, 20, 12, 20))
    p1 = _mk_seg(2, H, W, (0, 8, 0, 8))
    r = pq.pq_score([("e", (H, W), [g1, g2])], [("e", (H, W), [p1])])
    pc = r["per_class"][2]
    if pc["TP"] != 1 or pc["FN"] != 1 or pc["FP"] != 0:
        ok = False; det.append(f"fn count TP={pc['TP']} FN={pc['FN']}")
    # PQ = 1.0/(1+0+0.5) = 0.6667
    if abs(pc["PQ"] - 1.0 / 1.5) > 1e-9:
        ok = False; det.append(f"pq={pc['PQ']:.4f}")

    check("T3 PQ exact math (match/partial/FP/FN/empty)", ok,
          "; ".join(det) or "all exact")


def test_submission_validator():
    rng = np.random.RandomState(2)
    H, W = 12, 16
    ids = [f"test_{i:03d}" for i in range(4)]
    img_sizes = {iid: (H, W) for iid in ids}
    sample = pd.DataFrame({"image_id": ids, "segments": ["[]"] * 4})
    tmp = Path(tempfile.mkdtemp())
    sp = tmp / "sample_submission.csv"
    sample.to_csv(sp, index=False)

    def segs_cell(segs):
        return json.dumps([{"category_id": c,
                            "segmentation": {"size": [H, W],
                                             "counts": rle_mod.encode_rle(m)}}
                           for c, m in segs])

    m1 = np.zeros((H, W), bool); m1[0:6, 0:6] = True
    m2 = np.zeros((H, W), bool); m2[6:12, 6:12] = True
    m3 = np.zeros((H, W), bool); m3[0:6, 6:12] = True   # overlaps m1 region? no: cols6-12 rows0-6 disjoint from m1(0-6,0-6)? m1 rows0-6 cols0-6; m3 rows0-6 cols6-12 -> disjoint
    m_ov = np.zeros((H, W), bool); m_ov[2:8, 2:8] = True  # overlaps m1
    m_empty = np.zeros((H, W), bool)
    m_badsize = np.zeros((H, W), bool); m_badsize[:] = True

    ok = True
    det = []

    # valid submission
    rows = pd.DataFrame({
        "image_id": ids,
        "segments": [segs_cell([(2, m1), (3, m2)]), "[]",
                     segs_cell([(1, m3)]), "[]"]})
    try:
        df, stats = sub.save_and_validate_submission(
            rows, sp, img_sizes, tmp / "ok.csv")
        if stats["per_class"][2] != 1 or stats["empty_images"] != 2:
            ok = False; det.append("valid stats")
    except Exception as e:
        ok = False; det.append(f"valid rejected: {e}")

    def expect_fail(name, bad_rows, frag):
        nonlocal ok
        try:
            sub.validate_rows(bad_rows, sp, img_sizes)
            ok = False; det.append(f"{name} NOT caught")
        except Exception as e:
            if frag not in str(e):
                det.append(f"{name} wrong err: {str(e)[:80]}")

    # overlapping masks
    bad = rows.copy()
    bad.loc[0, "segments"] = segs_cell([(2, m1), (3, m_ov)])
    expect_fail("overlap", bad, "overlap")
    # empty mask
    bad = rows.copy()
    bad.loc[0, "segments"] = segs_cell([(2, m_empty)])
    expect_fail("empty", bad, "empty")
    # wrong size
    bad = rows.copy()
    bad.loc[0, "segments"] = json.dumps([{
        "category_id": 2,
        "segmentation": {"size": [H + 1, W],
                         "counts": rle_mod.encode_rle(m1)}}])
    # counts sum won't match H*W of declared size? size [13,16] sum = 13*16
    # but m1 encoded on 12x16 -> sum=192 != 208 -> caught as counts mismatch
    expect_fail("wrong_size", bad, "")
    # two stuff segments
    bad = rows.copy()
    bad.loc[0, "segments"] = segs_cell([(1, m1), (1, m2)])
    expect_fail("two_stuff", bad, "Stuff")
    # wrong row order
    bad = rows.copy()
    bad.loc[0, "image_id"], bad.loc[1, "image_id"] = \
        bad.loc[1, "image_id"], bad.loc[0, "image_id"]
    expect_fail("order", bad, "image_id")
    # bad category
    bad = rows.copy()
    bad.loc[0, "segments"] = segs_cell([(9, m1)])
    expect_fail("bad_cat", bad, "category_id")

    check("T4 submission validator (valid + 6 violation classes)", ok,
          "; ".join(det) or "all caught/passed")


def main():
    test_rle_parity()
    test_rle_roundtrip()
    test_pq_exact()
    test_submission_validator()
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n===== {npass}/{len(RESULTS)} checks PASS =====")
    sys.exit(0 if npass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
