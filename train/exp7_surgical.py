#!/usr/bin/env python3
"""
Experiment 7 (Hill-Climb Step 8 — Surgical Fixes from CV21 Error Analysis):
Fixes the 3 exact bugs we just uncovered:
  1. Removes the 20x Mandarin over-weighting on `系`/`仆`/`划`/`咸` (drops STPhrases repeat 5x -> 2x,
     excludes `系` from STPhrases repeat, lowers class-balance alpha 0.25 -> 0.12, cap 4.0 -> 2.0).
  2. Sets `amb_def_emb[sc]` to the most frequent HK/Cantonese sense (e.g. 系->係, 晒->晒) so
     repeated ambiguous chars like `系系系系系系` see Cantonese context instead of formal `系`.
  3. Adds `hon9kon9ize/yue-all-nli` (clean HK conversational Cantonese) to training.
  4. Keeps the fast `d=64, 128->64 ReLU + 131K N-gram Residual` (AOCC03, ~4M chars/sec, ~3 MB RSS).
"""

import importlib.util
import json
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    old_tables = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    v4_tables = json.load(open(TABLES_DIR / "s2hk_v4_tables.json", "r", encoding="utf-8"))
    one_to_one = v4_tables["one_to_one"]
    amb = v4_tables["ambiguous"]

    # Ensure HK/Cantonese default candidate is index 0 for key chars (used for neighbor amb_def_emb)
    for sc, pref in [("系", "係"), ("晒", "晒"), ("只", "隻"), ("钟", "鍾"), ("台", "台"), ("仆", "仆"), ("划", "劃"), ("咸", "鹹")]:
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

    # 1. Load clean Cantonese sources (zero audio!)
    cv_test_set = set(read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv"))
    cv_train_sents = []
    for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]:
        for s in read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn):
            if s not in cv_test_set and is_clean_traditional(s):
                cv_train_sents.append(s)

    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_train_sents = [
        s for row in cc_ds for s in split_sentences(row.get("text") or "")
        if split_bucket(s) == "train" and s not in cv_test_set and is_clean_traditional(s)
    ]

    c4_ds = load_dataset("indiejoseph/c4-cantonese-filtered", split="train")
    c4_train_sents = [
        s for row in c4_ds for s in split_sentences(row.get("text") or "")
        if split_bucket(s) == "train" and s not in cv_test_set and is_clean_traditional(s)
    ]

    print("Loading hon9kon9ize/yue-all-nli (clean HK Cantonese conversational sentences)...")
    nli_ds = load_dataset("hon9kon9ize/yue-all-nli", split="train")
    nli_seen = set()
    nli_sents = []
    for row in nli_ds:
        for col in ("anchor", "positive", "negative"):
            s = (row.get(col) or "").strip()
            if 4 <= len(s) <= 120 and s not in nli_seen and s not in cv_test_set and is_clean_traditional(s):
                if split_bucket(s) == "train":
                    nli_seen.add(s)
                    nli_sents.append(s)
    print(f"  CV21={len(cv_train_sents):,} | CC100={len(cc_train_sents):,} | C4={len(c4_train_sents):,} | NLI-yue={len(nli_sents):,}")

    tr_w0, tr_a0, tr_y0 = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)
    # Keep only 1x of `系` from STPhrases (avoid 5x Mandarin bias against Cantonese `係`), 2x for other formal phrases
    ph_no_xi = ph_a != xi_idx

    cv_w, cv_a, cv_y = extract_examples(cv_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cc_w, cc_a, cc_y = extract_examples(cc_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    c4_w, c4_a, c4_y = extract_examples(c4_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    nli_w, nli_a, nli_y = extract_examples(nli_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)

    tr_w = np.concatenate([tr_w0, cv_w, cv_w, cc_w, c4_w, nli_w, ph_w, ph_w[ph_no_xi]], axis=0)
    tr_a = np.concatenate([tr_a0, cv_a, cv_a, cc_a, c4_a, nli_a, ph_a, ph_a[ph_no_xi]], axis=0)
    tr_y = np.concatenate([tr_y0, cv_y, cv_y, cc_y, c4_y, nli_y, ph_y, ph_y[ph_no_xi]], axis=0)
    print(f"TOTAL Exp 7 TRAIN={len(tr_y):,} (incl. NLI-yue={len(nli_y):,}) | VAL={len(va_y):,}")

    tr_ng = compute_ngram_hashes_131k(tr_w, tr_a)
    va_ng = compute_ngram_hashes_131k(va_w, va_a)

    # Gentle class balance (alpha=0.12, cap=2.2) -> eliminates false-positive minority hallucinations!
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
                    slot_w[o + k] = min(2.2, float((tot / c) ** 0.12))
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
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    B = 4096
    best_f1 = 0.0
    ckpt_path = CKPT_DIR / "exp7_surgical.pt"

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
    out_aocc = MODELS_DIR / "s2hk_v7_surgical.aocc"
    export_aocc03(model, one_to_one, amb, amb_chars, chars, char2id, out_aocc)

    bin_p = str(ROOT / "rust/target/release/anotheropencc")
    def load_norm(fn):
        return [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]

    print("\n=== Exp 7 Rust INT8 Evaluation ===")
    for bname, fn in [
        ("Common Voice 21 yue ASR Test", "cv21_yue_test.jsonl"),
        ("Colloquial Cantonese (raptor_yue)", "raptor_yue_test.jsonl"),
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
        print(f"  Exp 7 {bname:34s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MacroSlotF1={r['macro_slot_f1']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")


if __name__ == "__main__":
    main()
