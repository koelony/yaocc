#!/usr/bin/env python3
"""
Experiment 8 (Final Hill-Climb — Push Multi-Sense F1 >= 90% at ~4M chars/sec & ~3 MB RSS):
1. Streams 3 recent row groups (2024-2026 HK web crawl, 60k docs) from
   `jed351/Cantonese-Web-Data/no_quotes/2013_2026_common_crawl.parquet` via pyarrow HTTP range
   reads (`columns=['text']`, zero full 644 MB download!), filtered to clean HK Traditional.
2. Trains our fast `AOCC03` architecture (`d=64, 128->64 ReLU + 131K N-gram Residual`) on MPS
   for 10 epochs with `alpha=0.18` (cap 2.5).
3. Exports INT8 `.aocc` and evaluates directly through the compiled Rust binary on ALL 5 eval
   suites (3 Golden + Wiki + Balanced Full-Coverage) + Rust latency & Peak RSS benchmark.
"""

import importlib.util
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import fsspec
import numpy as np
import opencc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from datasets import load_dataset

from prepare_data import WINDOW
from train_exp1 import svd_compress
from exp2_clean_and_train import compute_f1, load_st_phrases_examples, remap_old_dataset
from exp3_data_and_fast_relu import extract_examples, read_cv_tsv_sentences, split_bucket, split_sentences
from exp5_ngram_mlp import HybridNgramMLP, export_aocc03
from exp6_hybrid_131k import NGRAM_BUCKETS, compute_ngram_hashes_131k, is_clean_traditional

spec = importlib.util.spec_from_file_location(
    "normalizer", Path(__file__).resolve().parent.parent / "tables" / "normalizer.py"
)
norm_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(norm_mod)
normalize_popular = norm_mod.normalize_popular


ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
CKPT_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"


def load_cantonese_web_no_quotes(row_groups=(23, 24, 25), max_sents=250000, exclude_set=None) -> list[str]:
    cache_path = DATA_DIR / "cantonese_web_no_quotes_sents.txt"
    if cache_path.exists():
        sents = [l.strip() for l in open(cache_path, "r", encoding="utf-8") if l.strip()]
        print(f"Loaded {len(sents):,} cached Cantonese-Web-Data (no_quotes) sentences.")
        return sents

    url = "https://huggingface.co/datasets/jed351/Cantonese-Web-Data/resolve/main/no_quotes/2013_2026_common_crawl.parquet"
    print(f"Reading row groups {row_groups} from jed351/Cantonese-Web-Data/no_quotes (HTTP range, text column only)...")
    sents = []
    seen = set(exclude_set or ())
    with fsspec.open(url, "rb") as f:
        pf = pq.ParquetFile(f)
        for rg in row_groups:
            if rg >= pf.num_row_groups:
                continue
            tbl = pf.read_row_group(rg, columns=["text"])
            col = tbl["text"]
            for i in range(len(col)):
                txt = col[i].as_py()
                if not txt:
                    continue
                for s in split_sentences(txt):
                    if s not in seen and split_bucket(s) == "train" and is_clean_traditional(s):
                        seen.add(s)
                        sents.append(s)
                        if len(sents) >= max_sents:
                            break
                if len(sents) >= max_sents:
                    break
            print(f"  after rg {rg}: {len(sents):,} clean HK sentences")
            if len(sents) >= max_sents:
                break

    with open(cache_path, "w", encoding="utf-8") as f:
        for s in sents:
            f.write(s + "\n")
    return sents


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    old_tables = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    v4_tables = json.load(open(TABLES_DIR / "s2hk_v4_tables.json", "r", encoding="utf-8"))
    one_to_one = v4_tables["one_to_one"]
    amb = v4_tables["ambiguous"]

    for sc, pref in [("系", "係"), ("晒", "晒"), ("只", "隻"), ("钟", "鍾"), ("台", "台"), ("仆", "仆"), ("划", "劃"), ("咸", "鹹"), ("吓", "吓")]:
        if sc in amb and pref in amb[sc]:
            amb[sc] = [pref] + [c for c in amb[sc] if c != pref]

    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}
    xi_idx = amb_char_to_idx["系"]

    cand_offsets, cand_counts = [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        off += len(amb[c])

    emb_data = np.load(DATA_DIR / "cng_char_embeds.npz", allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}
    init_emb = svd_compress(emb_data["embeddings"], 64)
    t2s = opencc.OpenCC("t2s")

    # Gather all test sentences so ZERO test sentence can ever leak into web crawl
    exclude_set = set(read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv"))
    for fn in ["raptor_yue_test.jsonl", "wiki_yue_test.jsonl", "full_coverage_s2hk_test.jsonl", "golden_minimal_pairs.jsonl"]:
        p = EVAL_DIR / fn
        if p.exists():
            for l in open(p, "r", encoding="utf-8"):
                exclude_set.add(json.loads(l)["tgt"])

    # 1. Stream Cantonese-Web-Data (no_quotes)
    web_sents = load_cantonese_web_no_quotes(row_groups=(23, 24, 25), max_sents=250000, exclude_set=exclude_set)

    # 2. Existing clean sources
    cv_train_sents = []
    for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]:
        for s in read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn):
            if s not in exclude_set and is_clean_traditional(s):
                cv_train_sents.append(s)

    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_train_sents = [
        s for row in cc_ds for s in split_sentences(row.get("text") or "")
        if split_bucket(s) == "train" and s not in exclude_set and is_clean_traditional(s)
    ]

    c4_ds = load_dataset("indiejoseph/c4-cantonese-filtered", split="train")
    c4_train_sents = [
        s for row in c4_ds for s in split_sentences(row.get("text") or "")
        if split_bucket(s) == "train" and s not in exclude_set and is_clean_traditional(s)
    ]

    nli_ds = load_dataset("hon9kon9ize/yue-all-nli", split="train")
    nli_seen = set(exclude_set)
    nli_sents = []
    for row in nli_ds:
        for col in ("anchor", "positive", "negative"):
            s = (row.get(col) or "").strip()
            if 4 <= len(s) <= 120 and s not in nli_seen and split_bucket(s) == "train" and is_clean_traditional(s):
                nli_seen.add(s)
                nli_sents.append(s)

    tr_w0, tr_a0, tr_y0 = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)
    ph_no_xi = ph_a != xi_idx

    print("Extracting examples from Cantonese-Web-Data + CV21 + CC100 + C4 + NLI...")
    web_w, web_a, web_y = extract_examples(web_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cv_w, cv_a, cv_y = extract_examples(cv_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cc_w, cc_a, cc_y = extract_examples(cc_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    c4_w, c4_a, c4_y = extract_examples(c4_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    nli_w, nli_a, nli_y = extract_examples(nli_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)

    tr_w = np.concatenate([tr_w0, web_w, cv_w, cv_w, cc_w, c4_w, nli_w, ph_w, ph_w[ph_no_xi], ph_w[ph_no_xi]], axis=0)
    tr_a = np.concatenate([tr_a0, web_a, cv_a, cv_a, cc_a, c4_a, nli_a, ph_a, ph_a[ph_no_xi], ph_a[ph_no_xi]], axis=0)
    tr_y = np.concatenate([tr_y0, web_y, cv_y, cv_y, cc_y, c4_y, nli_y, ph_y, ph_y[ph_no_xi], ph_y[ph_no_xi]], axis=0)
    print(f"TOTAL Exp 8 TRAIN={len(tr_y):,} (incl. Web-no-quotes={len(web_y):,}) | VAL={len(va_y):,}")

    tr_ng = compute_ngram_hashes_131k(tr_w, tr_a)
    va_ng = compute_ngram_hashes_131k(va_w, va_a)

    # Balanced alpha=0.18, cap=2.5
    slot_counts = np.zeros(sum(cand_counts), dtype=np.float64)
    amb_totals = np.zeros(len(amb_chars), dtype=np.float64)
    offs_np = np.array(cand_offsets, dtype=np.int64)
    flat_slots = offs_np[tr_a] + tr_y
    np.add.at(slot_counts, flat_slots, 1.0)
    np.add.at(amb_totals, tr_a, 1.0)
    slot_w = np.ones(sum(cand_counts), dtype=np.float32)
    for a_idx, (o, cnt) in enumerate(zip(cand_offsets, cand_counts)):
        tot = amb_totals[a_idx]
        if tot > 0:
            for k in range(cnt):
                c = slot_counts[o + k]
                if c > 0:
                    slot_w[o + k] = min(2.5, float((tot / c) ** 0.18))
    sw = slot_w[flat_slots]
    sw = (sw / sw.mean()).astype(np.float32)

    tr_w_t = torch.from_numpy(tr_w.astype(np.int64))
    tr_a_t = torch.from_numpy(tr_a.astype(np.int64))
    tr_ng_t = torch.from_numpy(tr_ng.astype(np.int64))
    tr_y_t = torch.from_numpy(tr_y.astype(np.int64))
    sw_t = torch.from_numpy(sw)

    va_w_t = torch.from_numpy(va_w.astype(np.int64))
    va_a_t = torch.from_numpy(va_a.astype(np.int64))
    va_ng_t = torch.from_numpy(va_ng.astype(np.int64))
    va_y_t = torch.from_numpy(va_y.astype(np.int64))

    model = HybridNgramMLP(
        init_emb, cand_offsets, cand_counts, window=WINDOW, h1=128, h2=64,
        ngram_buckets=NGRAM_BUCKETS, dropout=0.1, ngram_dropout=0.20
    ).to(device)

    opt = torch.optim.AdamW([
        {"params": [model.embed.weight], "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [model.ngram_table.weight], "lr": 3e-3, "weight_decay": 1e-3},
        {"params": [p for n, p in model.named_parameters() if n not in ("embed.weight", "ngram_table.weight")], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    B = 4096
    best_f1 = 0.0
    ckpt_path = CKPT_DIR / "exp8_web_90f1.pt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for i in range(0, N, B):
            idx = perm[i : i + B]
            wb, ab, ngb, yb, swb = (
                tr_w_t[idx].to(device), tr_a_t[idx].to(device),
                tr_ng_t[idx].to(device), tr_y_t[idx].to(device), sw_t[idx].to(device),
            )
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(model(wb, ab, ngb), yb, reduction="none") * swb).mean()
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            steps += 1
        sched.step()

        model.eval()
        val_cor = 0
        val_conf = defaultdict(Counter)
        with torch.no_grad():
            for i in range(0, len(va_y_t), 4096):
                wb, ab, ngb, yb = (
                    va_w_t[i : i + 4096].to(device), va_a_t[i : i + 4096].to(device),
                    va_ng_t[i : i + 4096].to(device), va_y_t[i : i + 4096].to(device),
                )
                preds = model(wb, ab, ngb).argmax(dim=-1)
                val_cor += (preds == yb).sum().item()
                for a_i, y_i, p_i in zip(ab.cpu().tolist(), yb.cpu().tolist(), preds.cpu().tolist()):
                    val_conf[a_i][(y_i, p_i)] += 1
        val_aca = 100.0 * val_cor / len(va_y_t)
        mf1s = []
        for conf in val_conf.values():
            golds = set(y_i for (y_i, _) in conf.keys())
            if len(golds) >= 2:
                f1s = [
                    (2 * conf[(g, g)]) / (2 * conf[(g, g)] + sum(v for (y_i, p_i), v in conf.items() if p_i == g and y_i != g) + sum(v for (y_i, p_i), v in conf.items() if y_i == g and p_i != g))
                    for g in golds
                ]
                mf1s.append(sum(f1s) / len(f1s))
        val_f1 = 100.0 * sum(mf1s) / max(1, len(mf1s))
        dt = time.perf_counter() - t0
        mark = "*" if val_f1 > best_f1 else ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), ckpt_path)
        print(f"Epoch {ep:2d}/{epochs} | loss={loss_sum/steps:.4f} | val_ACA={val_aca:.2f}% | val_MultiF1={val_f1:.2f}% | {dt:.1f}s {mark}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    out_aocc = MODELS_DIR / "s2hk_v8_web.aocc"
    export_aocc03(model, one_to_one, amb, amb_chars, chars, char2id, out_aocc)

    bin_p = str(ROOT / "rust/target/release/anotheropencc")
    def load_norm(fn):
        return [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]

    print("\n=== Exp 8 Rust INT8 Evaluation (All 5 Benchmarks) ===")
    for bname, fn in [
        ("CV21 yue Golden", "cv21_yue_golden.jsonl"),
        ("Colloquial Cantonese Golden", "raptor_yue_golden.jsonl"),
        ("Hand-Verified Minimal Pairs", "golden_minimal_pairs.jsonl"),
        ("Cantonese Wiki (wiki_yue)", "wiki_yue_test.jsonl"),
        ("Balanced Full-Coverage", "full_coverage_s2hk_test.jsonl"),
    ]:
        pairs = load_norm(fn)
        preds = subprocess.run(
            [bin_p, str(out_aocc)],
            input="\n".join(s for s, _ in pairs) + "\n",
            text=True, capture_output=True, check=True,
        ).stdout.splitlines()
        preds = [normalize_popular(p) for p in preds]
        r = compute_f1(pairs, preds, amb)
        print(f"  Exp 8 {bname:30s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MacroSlotF1={r['macro_slot_f1']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")

    # Rust speed & RSS benchmark
    print("\n=== Exp 8 Rust Latency & Peak RSS ===")
    subprocess.run([bin_p, str(out_aocc), "--bench", str(EVAL_DIR / "bench_raptor.txt")], check=True)


if __name__ == "__main__":
    main()
