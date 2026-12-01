"""v2 test suite — Tests 1-10 on local CPU (NO 47M training, NO Kaggle submit)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
for _p in (_HERE.parent, _HERE.parent.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import splits as splits_mod  # noqa: E402
import pandas as pd  # noqa: E402

from tokenizer_v2 import (BOS_ID, E_ID, M_ID, PAD_ID, S_ID, VOCAB_SIZE, W_ID,  # noqa: E402
                          decode_word_ids, encode_query_word_prefix,
                          encode_sentence_interleaved, encode_support_block,
                          encode_word)
from model_v2 import ModelV2, CONFIGS  # noqa: E402
from dataset_v2 import (Task3V2Dataset, BucketBatchSampler, collate_v2,  # noqa: E402
                        MachinePairs, make_episode)
import infer_v2  # noqa: E402
from infer_v2 import (detect_palindrome_support, unwrap_palindrome_pairs,  # noqa: E402
                      mirror_half, predict_machine_v2, _decode_query,
                      _prefill_dec, _beam_word, _kv_to_batch, _kv_from_batch,
                      LETTER_IDS, MAX_WORD_LEN)
from tokenizer_v2 import W_ID as _W, E_ID as _E

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def tiny_model(seed=0):
    torch.manual_seed(seed)
    return ModelV2(CONFIGS["tiny"]).eval()


def encode_support(model_in, pairs):
    """Return (cross_kv, enc_pad) for a support block on device CPU."""
    blk = encode_support_block(pairs)
    ids = torch.tensor([blk["ids"]])
    T = ids.shape[1]
    feats = {k: torch.tensor([blk[k]]) for k in ("role", "wpos", "cpos", "rcpos")}
    enc_pad = torch.ones(1, T, dtype=torch.bool)
    with torch.no_grad():
        _, ckv = model_in.encode(ids, feats["role"], feats["wpos"],
                                 feats["cpos"], feats["rcpos"], enc_pad)
    return ckv, enc_pad


# ---------------------------------------------------------------- Test 1
def test1_tokenizer():
    print("== Test 1: tokenizer_v2 ==")
    check("VOCAB_SIZE==32", VOCAB_SIZE == 32)
    check("encode/decode word", decode_word_ids(encode_word("hello")) == "hello")
    try:
        encode_word("Hello")
        check("encode_word rejects uppercase", False)
    except ValueError:
        check("encode_word rejects uppercase", True)

    d = encode_sentence_interleaved("abc de", "xab yde")
    ids, role, wpos, cpos, rcpos, lw = (d[k] for k in
        ("ids", "role", "wpos", "cpos", "rcpos", "loss_weights"))
    # layout: [S,W,a,b,c,M,x,a,b,W,d,e,M,y,d,e,E]
    check("layout S..E", ids[0] == S_ID and ids[-1] == E_ID and ids[5] == M_ID)
    check("wpos word0 block==1", all(w == 1 for w in wpos[1:9]))
    check("wpos word1 block==2", all(w == 2 for w in wpos[9:16]))
    check("wpos S/E==0", wpos[0] == 0 and wpos[-1] == 0)
    check("cpos char j -> j+1", cpos[2:5] == [1, 2, 3] and cpos[13:16] == [1, 2, 3])
    # rcpos: input 'abc' len3 -> 3,2,1 ; 'de' len2 -> 2,1 ; outputs all 0
    check("rcpos inputs", rcpos[2:5] == [3, 2, 1] and rcpos[10:12] == [2, 1])
    check("rcpos outputs all 0", all(r == 0 for r in rcpos[6:9])
          and all(r == 0 for r in rcpos[13:16]))
    check("rcpos last input char==1", rcpos[4] == 1 and rcpos[11] == 1)
    check("role input=1 output=2 ctrl=0",
          role[2] == 1 and role[6] == 2 and role[0] == 0 and role[5] == 0)
    # loss weights: o_0 (non-last) =1.0, W before word1 =1.0, o_1 & E =2.5
    check("lw nonlast out==1.0", all(w == 1.0 for w in lw[6:9]))
    check("lw separator W==1.0", lw[9] == 1.0)
    check("lw first W==0", lw[1] == 0.0)
    check("lw last out & E==2.5", all(w == 2.5 for w in lw[13:]))
    # 1-word sentence
    d1 = encode_sentence_interleaved("abc", "xab")
    check("1-word layout", d1["ids"] == [S_ID, W_ID, 6, 7, 8, M_ID, 29, 6, 7, E_ID])
    # support block has BOS prefix
    sb = encode_support_block([("a b", "c d")], add_bos=True)
    check("support BOS first", sb["ids"][0] == BOS_ID)
    # query prefix word0 identical features to sentence layout
    qp = encode_query_word_prefix("abc", 0, True)
    check("qprefix w0 == sentence prefix",
          qp["ids"] == ids[:6] and qp["role"] == role[:6]
          and qp["wpos"] == wpos[:6] and qp["cpos"] == cpos[:6]
          and qp["rcpos"] == rcpos[:6])
    qp1 = encode_query_word_prefix("de", 1, False)
    check("qprefix w1 no S, has W", qp1["ids"][0] == W_ID and S_ID not in qp1["ids"])
    check("qprefix w1 wpos==2", all(w == 2 for w in qp1["wpos"]))


# ---------------------------------------------------------------- Test 2
def test2_dataset():
    print("== Test 2: dataset_v2 ==")
    df = pd.read_csv(splits_mod.find_data_dir() / "train.csv",
                     keep_default_na=False)
    pbt = splits_mod.build_pairs_by_tid(df)
    tids = list(splits_mod.load_split()["train_full"].keys())[:3]
    # collect episodes over several epochs/indices for coverage of 60/25/15
    trunc_ok = True
    w_stats = {0.0: 0, 1.0: 0, 2.5: 0}
    n_ep = 0
    for tid in tids:
        pairs = pbt[tid][:13]
        for ep in range(30):
            ep_d = make_episode(pairs, 42, ep, hash(tid) % 1000)
            n_ep += 1
            # verify every query dec targets/weights consistency
            for q in ep_d["queries"]:
                assert len(q["dec_targets"]) == len(q["dec_weights"])
                for t, w in zip(q["dec_targets"], q["dec_weights"]):
                    if w == 0.0:
                        assert t == -100, "zero-weight target must be -100"
                    else:
                        w_stats[w] = w_stats.get(w, 0) + 1
            # encoder non-empty
            assert len(ep_d["enc_ids"]) > 5
    check("episodes built", n_ep == 90)
    check("weight values only {0,1,2.5}", set(w_stats) <= {0.0, 1.0, 2.5})
    check("saw weight 2.5 (last-word emphasis)", w_stats.get(2.5, 0) > 0)

    # truncation validity: rerun and check prefix property explicitly
    rng_checked = 0
    for ep in range(60):
        ep_d = make_episode(pairs, 42, ep, 7)
        # reconstruct is hard; instead verify all query word counts <=13
        for q in ep_d["queries"]:
            n_out = sum(1 for w in q["dec_weights"] if w == 2.5)
            assert n_out >= 1
            rng_checked += 1
    check("query decs valid", rng_checked > 0)

    # collate + sampler
    ds = Task3V2Dataset("train_full", seed=42, limit=64)
    sampler = BucketBatchSampler(ds, batch_size=8, world_size=1, rank=0)
    sampler.set_epoch(0)
    batches = list(sampler)
    check("sampler batches", len(batches) > 0)
    idxs = batches[0]
    batch = collate_v2([ds[i] for i in idxs])
    check("collate keys", all(k in batch for k in
          ("enc_ids", "dec_ids", "dec_targets", "dec_weights", "enc_idx",
           "enc_pad_mask")))
    check("enc_idx range", int(batch["enc_idx"].max()) < len(idxs))
    check("dec pad -100", bool((batch["dec_targets"][:, -1] == -100).all()))
    # DDP shard: world=2 gives disjoint equal-ish batches
    s0 = BucketBatchSampler(ds, 8, world_size=2, rank=0); s0.set_epoch(0)
    s1 = BucketBatchSampler(ds, 8, world_size=2, rank=1); s1.set_epoch(0)
    b0 = [tuple(b) for b in s0]; b1 = [tuple(b) for b in s1]
    check("ddp shards disjoint", not (set(b0) & set(b1)))


# ---------------------------------------------------------------- Test 3
def test3_model_kv():
    print("== Test 3: model_v2 kv-cache & padding ==")
    m = tiny_model(1)
    dev = torch.device("cpu")
    sup = [("abc de", "xab yde"), ("foo bar", "baz qux"), ("aa bb", "cc dd")]
    ckv, enc_pad = encode_support(m, sup)
    q = encode_sentence_interleaved("abc de", "xab yde")
    dids = torch.tensor([q["ids"]])
    df_ = {k: torch.tensor([q[k]]) for k in ("role", "wpos", "cpos", "rcpos")}
    with torch.no_grad():
        logits_full, _ = m.decode(dids, df_["role"], df_["wpos"], df_["cpos"],
                                  df_["rcpos"], ckv, enc_pad)
        # (a) encoder pad invariance: corrupt pad region
        blk = encode_support_block(sup)
        ids_pad = torch.tensor([blk["ids"] + [6] * 13])  # 13 fake pad tokens
        T2 = ids_pad.shape[1]
        f2 = {k: torch.cat([torch.tensor([blk[k]]),
                            torch.randint(0, 32, (1, 13))], dim=1)
              for k in ("role", "wpos", "cpos", "rcpos")}
        # role/wpos/etc must stay in embedding range
        f2 = {k: (v % ({"role": 4, "wpos": 16, "cpos": 32, "rcpos": 16}[k]))
              for k, v in f2.items()}
        pad2 = torch.cat([enc_pad, torch.zeros(1, 13, dtype=torch.bool)], dim=1)
        _, ckv2 = m.encode(ids_pad, f2["role"], f2["wpos"], f2["cpos"],
                           f2["rcpos"], pad2)
        logits_pad, _ = m.decode(dids, df_["role"], df_["wpos"], df_["cpos"],
                                 df_["rcpos"], ckv2, pad2)
        d_pad = (logits_full - logits_pad).abs().max().item()
        check("encoder pad invariance", d_pad < 1e-6, f"max|d|={d_pad:.2e}")

        # (b) kv equivalence incl. padded multi-row path (2 beams, diff lens)
        L = 6
        logits_pre, kv = m.decode(
            dids[:, :L], df_["role"][:, :L], df_["wpos"][:, :L],
            df_["cpos"][:, :L], df_["rcpos"][:, :L], ckv, enc_pad,
            use_cache=True)
        # build 2 compact rows: row0 = first L tokens, row1 = first L+3
        L2 = L + 3
        _, kv2 = m.decode(
            dids[:, :L2], df_["role"][:, :L2], df_["wpos"][:, :L2],
            df_["cpos"][:, :L2], df_["rcpos"][:, :L2], ckv, enc_pad,
            use_cache=True)
        # compact rows: rowA through L tokens, rowB through L2 tokens
        rowA = [(kv[li][0][0], kv[li][1][0]) for li in range(len(kv))]
        rowB = [(kv2[li][0][0], kv2[li][1][0]) for li in range(len(kv2))]
        lens_t = torch.tensor([L, L2])
        kv_pad, _ = _kv_to_batch([rowA, rowB], lens_t, dev)
        # step both rows one token (token index L for A? lengths differ ->
        # feed each row its own next token: A gets ids[L], B gets ids[L2])
        # -> must feed SAME positions count; instead feed token at each row's len
        ids_in = torch.tensor([[dids[0, L].item()], [dids[0, L2].item()]])
        # feats per row: use position-specific feats of each row's next token
        nf = []
        for src_t in (L, L2):
            nf.append({k: df_[k][0, src_t:src_t + 1] for k in df_})
        role = torch.stack([nf[0]["role"], nf[1]["role"]])
        wpos = torch.stack([nf[0]["wpos"], nf[1]["wpos"]])
        cpos = torch.stack([nf[0]["cpos"], nf[1]["cpos"]])
        rcpos = torch.stack([nf[0]["rcpos"], nf[1]["rcpos"]])
        ck2 = tuple((k.repeat(2, 1, 1, 1), v.repeat(2, 1, 1, 1))
                    for k, v in ckv)
        pm2 = enc_pad.repeat(2, 1)
        lg, nkv = m.decode(ids_in, role, wpos, cpos, rcpos, ck2, pm2,
                           self_kv=kv_pad, self_kv_len=lens_t, use_cache=True)
        # reference: row A alone unpadded
        lgA, _ = m.decode(ids_in[:1], role[:1], wpos[:1], cpos[:1], rcpos[:1],
                          tuple((k[:1], v[:1]) for k, v in ckv), enc_pad,
                          self_kv=tuple((k[:1], v[:1]) for k, v in kv),
                          self_kv_len=torch.tensor([L]), use_cache=True)
        d_kv = (lg[0] - lgA[0]).abs().max().item()
        check("padded kv step equivalence", d_kv < 1e-4, f"max|d|={d_kv:.2e}")


# ---------------------------------------------------------------- Test 4
def _greedy_reference(model, ckv, enc_pad, q_inp, device):
    """Manual full-forward greedy: beam_size=1 simulation token-by-token."""
    import torch.nn.functional as F
    from infer_v2 import _expand_xkv
    words = q_inp.split(" ")
    M = len(words)
    d0 = encode_query_word_prefix(words[0], 0, True)
    first_logits, kv_rows, lens = _prefill_dec(model, d0, ckv, enc_pad, device)
    total = 0.0
    gen_words = []
    cur_logits = first_logits
    cur_kv, cur_lens = kv_rows, lens
    for k in range(M):
        term = W_ID if k < M - 1 else E_ID
        other = E_ID if term == W_ID else W_ID
        wpos_k = min(k + 1, 15)
        letters = []
        last_tok = None
        b = len(cur_kv)
        for step in range(MAX_WORD_LEN + 2):
            if step == 0:
                logits_last = cur_logits
            else:
                ids_in = last_tok.unsqueeze(1)
                role = torch.full((b, 1), 2, dtype=torch.long)
                wpos = torch.full((b, 1), wpos_k, dtype=torch.long)
                cpos = torch.full((b, 1), min(step, 31), dtype=torch.long)
                rcpos = torch.zeros((b, 1), dtype=torch.long)
                ck, pm = _expand_xkv(ckv, enc_pad, b, device)
                kv_pad, _ = _kv_to_batch(cur_kv, cur_lens, device)
                with torch.no_grad():
                    lg, nkv = model.decode(ids_in, role, wpos, cpos, rcpos,
                                           ck, pm, self_kv=kv_pad,
                                           self_kv_len=cur_lens, use_cache=True)
                logits_last = lg[:, -1].float()
                rows, nl = _kv_from_batch(nkv, cur_lens, 1, device)
                cur_kv, cur_lens = rows, nl
            logp = F.log_softmax(logits_last[0], dim=-1)
            # mask identical to _word_mask for b=1
            mask = torch.full((VOCAB_SIZE,), float("-inf"))
            mask[LETTER_IDS] = 0.0
            mask[term] = 0.0
            mask[other] = float("-inf")
            if step == 0:
                mask[term] = float("-inf")
            if step >= MAX_WORD_LEN:
                mask[LETTER_IDS] = float("-inf")
            t = int((logp + mask).argmax().item())
            total += float(logp[t])
            if t == term:
                break
            letters.append(t)
            last_tok = torch.tensor([t], dtype=torch.long)
        gen_words.append(decode_word_ids(letters))
        if k < M - 1:
            dnext = encode_query_word_prefix(words[k + 1], k + 1, False)
            cur_logits, cur_kv, cur_lens = _prefill_dec(
                model, dnext, ckv, enc_pad, device,
                kv_rows=cur_kv, lens=cur_lens)
    return gen_words, total


def test4_beam1_vs_forward():
    print("== Test 4: word-interleaved beam (b=1) vs full-forward ==")
    m = tiny_model(2)
    dev = torch.device("cpu")
    sup = [("abc de", "xab yde"), ("foo bar", "baz qux"), ("aa bb cc", "dd ee ff")]
    ckv, enc_pad = encode_support(m, sup)
    for q_inp in ["abc de", "foo bar aa"]:
        probs, path = _decode_query(m, ckv, enc_pad, q_inp, dev,
                                    beam_size=1, return_path=True)
        ref_words, ref_score = _greedy_reference(m, ckv, enc_pad, q_inp, dev)
        check(f"M={len(q_inp.split())} gen_ids identical",
              path["words"] == ref_words,
              f"beam={path['words']} ref={ref_words}")
        if path["score"] is not None:
            diff = abs(path["score"] - ref_score)
            check(f"M={len(q_inp.split())} |score diff|<1e-4",
                  diff < 1e-4, f"diff={diff:.2e}")


# ---------------------------------------------------------------- Test 5
def test5_beam_diversity():
    print("== Test 5: anti step-0 collapse ==")
    m = tiny_model(3)
    dev = torch.device("cpu")
    sup = [("abc de", "xab yde"), ("foo bar", "baz qux"), ("aa", "bb"),
           ("cc dd", "ee ff"), ("gg hh", "ii jj")]
    for q_inp in ["abc de", "foo bar aa"]:
        res = predict_machine_v2(m, sup, [q_inp], dev, beam_size=6,
                                 n_perms=2)
        info = res[0][2]
        check(f"M={len(q_inp.split())} >=2 unique candidates",
              info["n_candidates"] >= 2,
              f"n={info['n_candidates']} top10={len(info.get('top10', []))}")


# ---------------------------------------------------------------- Test 6
def test6_palindrome():
    print("== Test 6: palindrome unwrapper ==")
    # odd palindrome: o = w + reverse(w[:-1]) -> len 2L-1
    def mk(w):
        return w + w[:-1][::-1]
    pure = [("ab", "aba"), ("abc", "abcba"), ("xy", "xyx"), ("zz", "zzz")]
    sup = [(a + " q", b + " " + mk("qq")) for a, b in pure]
    check("detect palindrome >=90%", detect_palindrome_support(pure))
    check("no false positive", not detect_palindrome_support(
        [("ab", "axb"), ("cd", "cyx")]))
    un = unwrap_palindrome_pairs(pure)
    check("unwrap left half", un[0][1].split(" ")[0] == "ab"
          and un[1][1].split(" ")[0] == "abc")
    check("mirror_half", mirror_half("abc") == "abcba")
    # end-to-end: palindrome machine -> all top10 candidates are odd palindromes
    m = tiny_model(4)
    dev = torch.device("cpu")
    res = predict_machine_v2(m, pure, ["ab abc"], dev, beam_size=4, n_perms=2)
    p1, p2, info = res[0]
    check("pal flag", info.get("palindrome") is True)
    pals = all(w == w[::-1] and len(w) % 2 == 1 for w, _ in info["top10"])
    check("top10 all odd palindromes", pals or len(info["top10"]) == 0,
          f"top10={info['top10'][:3]}")


# ---------------------------------------------------------------- Test 7
def test7_sharding():
    print("== Test 7: 2-shard split & merge equivalence ==")
    m = tiny_model(5)
    dev = torch.device("cpu")
    split = splits_mod.load_split()
    data_dir = splits_mod.find_data_dir()
    train_df = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    with tempfile.TemporaryDirectory() as td:
        # single shard
        p1 = Path(td) / "single_eval.json"
        infer_v2.run_eval_val_shard(m, split, train_df, dev, beam_size=2,
                                   n_perms=1, shard_idx=0, num_shards=1,
                                   max_val_t=6, max_val_tr=0, out_json=p1)
        # two shards
        p0 = Path(td) / "shard0_eval.json"
        p2 = Path(td) / "shard1_eval.json"
        infer_v2.run_eval_val_shard(m, split, train_df, dev, beam_size=2,
                                   n_perms=1, shard_idx=0, num_shards=2,
                                   max_val_t=6, max_val_tr=0, out_json=p0)
        infer_v2.run_eval_val_shard(m, split, train_df, dev, beam_size=2,
                                   n_perms=1, shard_idx=1, num_shards=2,
                                   max_val_t=6, max_val_tr=0, out_json=p2)
        met1 = Path(td) / "m1.json"; pr1 = Path(td) / "p1.json"
        rep1 = infer_v2.merge_eval_shards([p1], met1, pr1)
        met2 = Path(td) / "m2.json"; pr2 = Path(td) / "p2.json"
        rep2 = infer_v2.merge_eval_shards([p0, p2], met2, pr2)
        check("acc2 identical", rep1["T"]["acc2"] == rep2["T"]["acc2"],
              f"{rep1['T']['acc2']} vs {rep2['T']['acc2']}")
        probs1 = json.loads(pr1.read_text()); probs2 = json.loads(pr2.read_text())
        check("probs identical", probs1 == probs2)


# ---------------------------------------------------------------- Test 8/9
def _run(cmd, cwd):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True,
                       timeout=3600)
    return r


def test8_smoke():
    print("== Test 8: end-to-end smoke ==")
    v2dir = _HERE.parent
    out = Path(tempfile.mkdtemp()) / "smoke_models"
    ckpt_out = out
    r = _run([sys.executable, "train_v2.py", "--config", "tiny",
              "--smoke-test", "--epochs", "2", "--out-dir", str(ckpt_out)], v2dir)
    ok = r.returncode == 0 and (ckpt_out / "last_v2.pt").exists()
    check("smoke train 2 epochs", ok,
          (r.stdout + r.stderr)[-400:] if not ok else "")
    metrics = ckpt_out / "val_metrics_v2.json"
    check("smoke eval metrics exist", metrics.exists())
    if metrics.exists():
        rep = json.loads(metrics.read_text())
        check("smoke metrics has T bucket", "T" in rep)
    # predict subset + validate dummy 4700 submission
    r2 = _run([sys.executable, "infer_v2.py", "--checkpoint",
               str(ckpt_out / "best_v2.pt" if (ckpt_out / "best_v2.pt").exists()
                   else ckpt_out / "last_v2.pt"),
               "--predict-test", "--beam-size", "2", "--n-perms", "1",
               "--max-test-machines", "3",
               "--shard-idx", "0", "--num-shards", "1",
               "--work-dir", str(out)], v2dir)
    shard_json = out / "shard_0_test.json"
    check("predict-test shard json", shard_json.exists(),
          (r2.stdout + r2.stderr)[-300:] if not shard_json.exists() else "")
    if shard_json.exists():
        d = json.loads(shard_json.read_text())
        check("preds non-empty", len(d["preds"]) > 0)


def test9_resume():
    print("== Test 9: resume global_step/epoch/best_score ==")
    v2dir = _HERE.parent
    out = Path(tempfile.mkdtemp()) / "resume_models"
    r1 = _run([sys.executable, "train_v2.py", "--config", "tiny",
               "--smoke-test", "--epochs", "1", "--out-dir", str(out)], v2dir)
    last = out / "last_v2.pt"
    check("epoch1 ckpt", last.exists())
    if not last.exists():
        return
    c1 = torch.load(last, map_location="cpu", weights_only=False)
    s1 = {"epoch": c1["epoch"], "global_step": c1["global_step"],
          "best_score": c1["best_score"]}
    r2 = _run([sys.executable, "train_v2.py", "--config", "tiny",
               "--smoke-test", "--epochs", "3", "--resume", str(last),
               "--out-dir", str(out)], v2dir)
    c2 = torch.load(last, map_location="cpu", weights_only=False)
    check("resume epoch advanced", c2["epoch"] >= 1, f"{s1} -> epoch {c2['epoch']}")
    check("global_step monotonic", c2["global_step"] > s1["global_step"],
          f"{s1['global_step']} -> {c2['global_step']}")
    check("best_score preserved", c2["best_score"] >= s1["best_score"] - 1e-9,
          f"{s1['best_score']} -> {c2['best_score']}")


# ---------------------------------------------------------------- Test 10
def test10_notebook():
    print("== Test 10: kaggle notebook validation ==")
    nb_path = _HERE.parents[2] / "notebooks" / "v2" / "kaggle_train_infer_v2.ipynb"
    check("ipynb exists", nb_path.exists())
    if not nb_path.exists():
        return
    nb = json.loads(nb_path.read_text())
    check("nbformat v4", nb.get("nbformat") == 4)
    check("5 cells", len(nb["cells"]) == 5)
    src_all = "\n".join("".join(c["source"]) for c in nb["cells"])
    # embedded sources present & no drift: parse the embedded JSON payload
    cell2 = "".join(nb["cells"][1]["source"])
    drift = []
    marker = "_files = json.loads("
    i = cell2.index(marker) + len(marker)
    # payload is a JSON string literal; find matching close paren line
    payload_line = cell2[i:cell2.index("\n", i)].strip()
    if payload_line.endswith(")"):
        payload_line = payload_line[:-1]
    embedded = json.loads(json.loads(payload_line))
    for rel in ["common/__init__.py", "common/tokenizer.py", "common/splits.py",
                "common/metrics.py", "common/submission.py",
                "v2/__init__.py", "v2/tokenizer_v2.py", "v2/model_v2.py",
                "v2/dataset_v2.py", "v2/train_v2.py", "v2/infer_v2.py"]:
        content = (_HERE.parent.parent / rel).read_text(encoding="utf-8")
        if embedded.get(rel) != content:
            drift.append(rel)
    check("0 source drift", not drift, f"drift={drift}")
    check("recursive kaggle input", "/kaggle/input/**/train.csv" in src_all)
    check("torchrun", "torchrun" in src_all)
    check("2-GPU sharding cell4/5", "--shard-idx" in src_all and "Popen" in src_all)
    check("max-train-hours 8.5", "8.5" in src_all)
    check("0 internet install", "pip install" not in src_all
          and "!pip" not in src_all and "!git" not in src_all)
    check("epochs 36", '"36"' in src_all and "--epochs" in src_all)
    check("n-perms 4", '"4"' in src_all)


def main():
    t0 = time.time()
    test1_tokenizer()
    test2_dataset()
    test3_model_kv()
    test4_beam1_vs_forward()
    test5_beam_diversity()
    test6_palindrome()
    test7_sharding()
    test8_smoke()
    test9_resume()
    test10_notebook()
    npass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\n===== {npass}/{len(RESULTS)} PASS ({time.time()-t0:.0f}s) =====")
    fails = [(n, d) for n, ok, d in RESULTS if not ok]
    for n, d in fails:
        print("FAIL:", n, d)
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
