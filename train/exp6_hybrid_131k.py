#!/usr/bin/env python3
"""
Experiment 6 (Hill-Climb Step 7 — Push Multi-Sense F1 toward 90%+):
1. Adds `indiejoseph/c4-cantonese-filtered` (authentic HK Cantonese web text, train bucket only)
   with a Simplified-pollution filter so web-scraped Traditional labels are spotless.
2. Expands Hashed N-gram Residual table 32K -> 131,072 buckets (4x fewer hash collisions!)
   with tuned ngram_lr=3e-3, weight_decay=1e-3, ngram_dropout=0.20.
3. Restores d=64 embeddings with FastReLU (128 -> 64) and balanced alpha=0.25.
4. Exports AOCC03 INT8 binary -> models/s2hk_v6_hybrid131k.aocc (~1.8 MB mmap, ~3.5-4M chars/sec in Rust).
"""

import importlib.util
import json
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
from exp5_ngram_mlp import HybridNgramMLP, export_aocc03, predict_hybrid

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

NGRAM_BUCKETS = 131072
NGRAM_MASK = NGRAM_BUCKETS - 1

# Pure Simplified-only chars that should never appear in clean Traditional Cantonese ground truth
SIMP_ONLY = set("这们来时会发关联电机国学点对这经动实进过还产现发体")


def is_clean_traditional(s: str) -> bool:
    return not any(c in SIMP_ONLY for c in s)


def compute_ngram_hashes_131k(wins: np.ndarray, ambs: np.ndarray) -> np.ndarray:
    a = ambs.astype(np.uint64)
    l3 = wins[:, 1].astype(np.uint64)
    l2 = wins[:, 2].astype(np.uint64)
    l1 = wins[:, 3].astype(np.uint64)
    r1 = wins[:, 4].astype(np.uint64)
    r2 = wins[:, 5].astype(np.uint64)
    r3 = wins[:, 6].astype(np.uint64)

    M1 = np.uint64(0x9E3779B97F4A7C15)
    M2 = np.uint64(0xBF58476D1CE4E5B9)
    M3 = np.uint64(0x94D049BB133111EB)
    M4 = np.uint64(0x517CC1B727220A95)

    def mix(x: np.ndarray) -> np.ndarray:
        x = x ^ (x >> np.uint64(30))
        x = x * M2
        x = x ^ (x >> np.uint64(27))
        return (x & np.uint64(NGRAM_MASK)).astype(np.int32)

    h0 = mix(a * M1 ^ l1 * M2 ^ np.uint64(1))
    h1 = mix(a * M1 ^ r1 * M3 ^ np.uint64(2))
    h2 = mix(a * M1 ^ l1 * M2 ^ r1 * M3 ^ np.uint64(3))
    h3 = mix(a * M1 ^ l2 * M4 ^ l1 * M2 ^ np.uint64(4))
    h4 = mix(a * M1 ^ r1 * M3 ^ r2 * M4 ^ np.uint64(5))
    h5 = mix(a * M1 ^ l3 * M3 ^ l2 * M4 ^ l1 * M2 ^ np.uint64(6))
    h6 = mix(a * M1 ^ r1 * M2 ^ r2 * M4 ^ r3 * M3 ^ np.uint64(7))
    return np.stack([h0, h1, h2, h3, h4, h5, h6], axis=1)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    old_tables = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    v4_tables = json.load(open(TABLES_DIR / "s2hk_v4_tables.json", "r", encoding="utf-8"))
    one_to_one = v4_tables["one_to_one"]
    amb = v4_tables["ambiguous"]
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}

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

    # Gather all clean Traditional Cantonese sources (zero audio!)
    cv_test_set = set(read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv"))
    cv_train_sents = []
    for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]:
        for s in read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn):
            if s not in cv_test_set and is_clean_traditional(s):
                cv_train_sents.append(s)

    print("Loading indiejoseph/cc100-yue (clean Traditional filter)...")
    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_train_sents = []
    for row in cc_ds:
        for s in split_sentences(row.get("text") or ""):
            if split_bucket(s) == "train" and s not in cv_test_set and is_clean_traditional(s):
                cc_train_sents.append(s)

    print("Loading indiejoseph/c4-cantonese-filtered (clean Traditional filter)...")
    c4_ds = load_dataset("indiejoseph/c4-cantonese-filtered", split="train")
    c4_train_sents = []
    for row in c4_ds:
        for s in split_sentences(row.get("text") or ""):
            if split_bucket(s) == "train" and s not in cv_test_set and is_clean_traditional(s):
                c4_train_sents.append(s)
    print(f"  CV21={len(cv_train_sents):,} | CC100-yue={len(cc_train_sents):,} | C4-yue={len(c4_train_sents):,}")

    tr_w0, tr_a0, tr_y0 = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)
    cv_w, cv_a, cv_y = extract_examples(cv_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cc_w, cc_a, cc_y = extract_examples(cc_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    c4_w, c4_a, c4_y = extract_examples(c4_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)

    tr_w = np.concatenate([tr_w0, cv_w, cv_w, cc_w, c4_w] + [ph_w] * 5, axis=0)
    tr_a = np.concatenate([tr_a0, cv_a, cv_a, cc_a, c4_a] + [ph_a] * 5, axis=0)
    tr_y = np.concatenate([tr_y0, cv_y, cv_y, cc_y, c4_y] + [ph_y] * 5, axis=0)
    print(f"TOTAL Exp 6 TRAIN={len(tr_y):,} (incl. C4-yue={len(c4_y):,}) | VAL={len(va_y):,}")

    tr_ng = compute_ngram_hashes_131k(tr_w, tr_a)
    va_ng = compute_ngram_hashes_131k(va_w, va_a)

    # Balanced alpha=0.25 (capped at 4.0)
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
                    slot_w[o + k] = min(4.0, float((tot / c) ** 0.25))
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
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Exp 6 HybridNgramMLP(131K, d=64) params: {total_params:,} | Est INT8 size: {total_params/1024:.1f} KB")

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
    ckpt_path = CKPT_DIR / "exp6_hybrid_131k_d64.pt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for i in range(0, N, B):
            idx = perm[i : i + B]
            wb = tr_w_t[idx].to(device)
            ab = tr_a_t[idx].to(device)
            ngb = tr_ng_t[idx].to(device)
            yb = tr_y_t[idx].to(device)
            swb = sw_t[idx].to(device)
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
                wb = va_w_t[i : i + 4096].to(device)
                ab = va_a_t[i : i + 4096].to(device)
                ngb = va_ng_t[i : i + 4096].to(device)
                yb = va_y_t[i : i + 4096].to(device)
                preds = model(wb, ab, ngb).argmax(dim=-1)
                val_cor += (preds == yb).sum().item()
                for a_i, y_i, p_i in zip(ab.cpu().tolist(), yb.cpu().tolist(), preds.cpu().tolist()):
                    val_conf[a_i][(y_i, p_i)] += 1
        val_aca = 100.0 * val_cor / len(va_y_t)
        mf1s = []
        for conf in val_conf.values():
            golds = set(y_i for (y_i, _) in conf.keys())
            if len(golds) >= 2:
                f1s = []
                for g in golds:
                    tp = conf[(g, g)]
                    fp = sum(v for (y_i, p_i), v in conf.items() if p_i == g and y_i != g)
                    fn = sum(v for (y_i, p_i), v in conf.items() if y_i == g and p_i != g)
                    f1s.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
                mf1s.append(sum(f1s) / len(f1s))
        val_f1 = 100.0 * sum(mf1s) / max(1, len(mf1s))
        dt = time.perf_counter() - t0
        mark = "*" if val_f1 > best_f1 else ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), ckpt_path)
        print(f"Epoch {ep:2d}/{epochs} | loss={loss_sum/steps:.4f} | val_ACA={val_aca:.2f}% | val_MultiF1={val_f1:.2f}% | {dt:.1f}s {mark}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    out_aocc = MODELS_DIR / "s2hk_v6_hybrid131k.aocc"
    export_aocc03(model, one_to_one, amb, amb_chars, chars, char2id, out_aocc)

    # Evaluate using the Rust binary directly (verifies INT8 + hash parity!)
    import subprocess
    bin_p = str(ROOT / "rust/target/release/anotheropencc")
    def load_norm(fn):
        return [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]

    print("\n=== Exp 6 Rust INT8 Evaluation ===")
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
        print(f"  Exp 6 {bname:34s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MacroSlotF1={r['macro_slot_f1']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")


if __name__ == "__main__":
    main()
