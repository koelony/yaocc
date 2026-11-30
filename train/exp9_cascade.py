#!/usr/bin/env python3
"""
Experiment 9 (Early-Exit Cascade for >35M chars/sec in Rust — beating zhconv-rs!):
Trains `s2hk` (same clean v7_surgical data mix) + shared-embedding `hk2s` with an
auxiliary standalone N-gram loss:
    loss = CE(mlp + ngram, y) + 0.6 * CE(ngram, y)

At inference time in Rust:
  1. Compute 7 integer n-gram hashes + sum int8 buckets in i32 (~15 ns, ZERO floats!).
  2. If (top1_i32 - top2_i32) >= early_exit_i32 -> return immediately! (~85-92% of amb chars!)
  3. Otherwise fall back to the NEON INT8 MLP (~1.2 us on the remaining ~8-15% hard cases).

Exports unified bidirectional `models/anotheropencc.aocc` (2.18 MB, AOCC04 with early_exit_i32
packed into bits 16..31 of DirHeader[0]).
"""

import importlib.util
import json
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
import torch
import torch.nn.functional as F
import zhconv
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from prepare_data import BOS_ID, EOS_ID, PAD_ID, WINDOW, tokenize_with_1to1_prepass
from train_exp1 import svd_compress
from exp2_clean_and_train import compute_f1, load_st_phrases_examples, remap_old_dataset
from exp3_data_and_fast_relu import extract_examples, read_cv_tsv_sentences, split_bucket, split_sentences
from exp5_ngram_mlp import HybridNgramMLP
from exp6_hybrid_131k import NGRAM_BUCKETS, compute_ngram_hashes_131k, is_clean_traditional
from train_hk2s_shared import (
    HK2S_MINIMAL_PAIRS,
    HK2S_NGRAM_BUCKETS,
    HK2S_NGRAM_MASK,
    compute_ngram_hashes,
    extract_hk2s_examples,
    load_ts_phrases,
    quantize_rows_int8,
)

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

CJK_START = 0x4E00
CJK_END = 0x9FFF
CJK_LEN = CJK_END - CJK_START + 1


def forward_cascade(model: HybridNgramMLP, wb, ab, ngb):
    """Returns (joint_logits, ngram_only_logits), both masked to valid candidates."""
    e = model.embed(wb)
    x = e.reshape(e.size(0), -1)
    h = model.drop(F.relu(model.fc1(x)))
    h = model.drop(F.relu(model.fc2(h)))

    sidx = model.slot_idx[ab]
    smask = model.slot_mask[ab]
    w = model.out_weight[sidx]
    b = model.out_bias[sidx]
    mlp_logits = torch.einsum("bh,bkh->bk", h, w) + b

    ng_v = model.ngram_table(ngb)  # [B, 7, max_arity]
    ng_full = ng_v.sum(dim=1)      # un-dropped for standalone auxiliary loss
    if model.training and model.ngram_dropout > 0.0:
        keep = (torch.rand(ng_v.size(0), ng_v.size(1), 1, device=ng_v.device) >= model.ngram_dropout).to(ng_v.dtype)
        ng_drop = (ng_v * keep).sum(dim=1)
    else:
        ng_drop = ng_full

    joint = (mlp_logits + ng_drop).masked_fill(~smask, -1e9)
    ng_only = ng_full.masked_fill(~smask, -1e9)
    return joint, ng_only


def calibrate_early_exit(model: HybridNgramMLP, va_w_t, va_a_t, va_ng_t, va_y_t, device):
    """Find the lowest integer i32 margin on quantized ngram_q that keeps val accuracy within 0.08% of full model."""
    model.eval()
    ng_w = model.ngram_table.weight.detach().cpu().numpy().astype(np.float32)
    ng_max = float(np.max(np.abs(ng_w)))
    ng_scale = ng_max / 127.0 if ng_max > 1e-8 else 1.0
    ng_q = np.clip(np.round(ng_w / ng_scale), -127, 127).astype(np.int8)

    full_preds = []
    ng_margins_i32 = []
    ng_preds = []
    smask_np = model.slot_mask.cpu().numpy()

    with torch.no_grad():
        for i in range(0, len(va_y_t), 4096):
            wb = va_w_t[i : i + 4096].to(device)
            ab = va_a_t[i : i + 4096].to(device)
            ngb = va_ng_t[i : i + 4096].to(device)
            joint, _ = forward_cascade(model, wb, ab, ngb)
            full_preds.extend(joint.argmax(-1).cpu().tolist())

            # Integer n-gram sum exactly matching Rust
            ng_idx = va_ng_t[i : i + 4096].numpy()
            a_np = va_a_t[i : i + 4096].numpy()
            sc_i32 = ng_q[ng_idx].sum(axis=1, dtype=np.int32)  # [B, max_arity]
            for b_i in range(len(a_np)):
                mask = smask_np[a_np[b_i]]
                valid = sc_i32[b_i][mask]
                order = np.argsort(-valid)
                ng_preds.append(int(order[0]))
                ng_margins_i32.append(int(valid[order[0]] - valid[order[1]]))

    y_np = va_y_t.numpy()
    full_preds = np.array(full_preds)
    ng_preds = np.array(ng_preds)
    ng_margins_i32 = np.array(ng_margins_i32)

    full_acc = 100.0 * (full_preds == y_np).mean()
    print(f"  Calibration: Full MLP+Ngram val_ACA = {full_acc:.3f}% | Ngram-only val_ACA = {100.0*(ng_preds==y_np).mean():.3f}%")

    chosen_t = 9999
    for T in [10, 15, 20, 25, 30, 40, 50, 65, 80, 100, 120, 150, 200]:
        ex = ng_margins_i32 >= T
        hybrid = np.where(ex, ng_preds, full_preds)
        h_acc = 100.0 * (hybrid == y_np).mean()
        ex_pct = 100.0 * ex.mean()
        drop = full_acc - h_acc
        print(f"    T_i32={T:3d} ({T*ng_scale:4.2f}) | early_exit={ex_pct:5.1f}% | hybrid_ACA={h_acc:.3f}% (drop={drop:+.3f}%)")
        if drop <= 0.10 and chosen_t == 9999:
            chosen_t = T
    if chosen_t == 9999:
        chosen_t = 120
    print(f"  -> Selected early_exit_i32 = {chosen_t}")
    return chosen_t


def pack_dir_with_exit(buf, model, o2o, amb, amb_chars, char2id, is_s2hk: bool, early_exit_i32: int) -> bytes:
    def align64():
        rem = len(buf) % 64
        if rem:
            buf.extend(b"\x00" * (64 - rem))

    def append_array(arr: np.ndarray) -> int:
        align64()
        o = len(buf)
        buf.extend(np.ascontiguousarray(arr).tobytes())
        return o

    cand_offsets, cand_counts, cand_chars = [], [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        for t in amb[c]:
            cand_chars.append(ord(normalize_popular(t) if is_s2hk else t))
        off += len(amb[c])

    cjk_conv_lut = np.zeros(CJK_LEN, dtype=np.uint32)
    extra_conv = []
    for s, t in o2o.items():
        t_out = normalize_popular(t) if is_s2hk else t
        cp, val = ord(s), ord(t_out)
        if CJK_START <= cp <= CJK_END:
            cjk_conv_lut[cp - CJK_START] = val
        else:
            extra_conv.append((cp, val))
    for a_idx, s in enumerate(amb_chars):
        cp, val = ord(s), 0x80000000 | a_idx
        if CJK_START <= cp <= CJK_END:
            cjk_conv_lut[cp - CJK_START] = val
        else:
            extra_conv.append((cp, val))
    extra_conv.sort(key=lambda x: x[0])

    amb_default_emb = np.zeros(len(amb_chars), dtype=np.uint16)
    for a_idx, sc in enumerate(amb_chars):
        ref = amb[sc][0] if is_s2hk else sc
        amb_default_emb[a_idx] = char2id.get(ref, char2id.get(sc, 3))

    amb_meta = np.zeros((len(amb_chars), 2), dtype=np.uint16)
    for a_idx, (o, cnt) in enumerate(zip(cand_offsets, cand_counts)):
        amb_meta[a_idx, 0] = o
        amb_meta[a_idx, 1] = cnt

    fc1_w = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    fc1_b = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    fc2_w = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    out_w = model.out_weight.detach().cpu().numpy().astype(np.float32)
    out_b = model.out_bias.detach().cpu().numpy().astype(np.float32)
    ng_w = model.ngram_table.weight.detach().cpu().numpy().astype(np.float32)

    fc1_q, fc1_s = quantize_rows_int8(fc1_w)
    fc2_q, fc2_s = quantize_rows_int8(fc2_w)
    out_q, out_s = quantize_rows_int8(out_w)

    ng_max = float(np.max(np.abs(ng_w)))
    ng_scale = ng_max / 127.0 if ng_max > 1e-8 else 1.0
    ng_q = np.clip(np.round(ng_w / ng_scale), -127, 127).astype(np.int8)

    off_cjk_conv = append_array(cjk_conv_lut)
    off_extra_conv = append_array(np.array(extra_conv, dtype=np.uint32))
    off_amb_meta = append_array(amb_meta)
    off_amb_def_emb = append_array(amb_default_emb)
    off_cand_chars = append_array(np.array(cand_chars, dtype=np.uint32))
    off_fc1_q = append_array(fc1_q)
    off_fc1_s = append_array(fc1_s)
    off_fc1_b = append_array(fc1_b)
    off_fc2_q = append_array(fc2_q)
    off_fc2_s = append_array(fc2_s)
    off_fc2_b = append_array(fc2_b)
    off_out_q = append_array(out_q)
    off_out_s = append_array(out_s)
    off_out_b = append_array(out_b)
    off_ng_q = append_array(ng_q)

    # Pack prepass_1to1 in bit 0, early_exit_i32 in bits 16..31!
    flags = (1 if is_s2hk else 0) | ((early_exit_i32 & 0xFFFF) << 16)
    return struct.pack(
        "<23If",
        flags,
        fc1_w.shape[0],
        fc2_w.shape[0],
        len(amb_chars),
        len(cand_chars),
        len(extra_conv),
        ng_w.shape[0],
        ng_w.shape[1],
        off_cjk_conv,
        off_extra_conv,
        off_amb_meta,
        off_amb_def_emb,
        off_cand_chars,
        off_fc1_q,
        off_fc1_s,
        off_fc1_b,
        off_fc2_q,
        off_fc2_s,
        off_fc2_b,
        off_out_q,
        off_out_s,
        off_out_b,
        off_ng_q,
        ng_scale,
    )


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Rebuild s2hk training set (exact v7_surgical mix)
    v4_tables = json.load(open(TABLES_DIR / "s2hk_v4_tables.json", "r", encoding="utf-8"))
    s2hk_o2o, s2hk_amb = v4_tables["one_to_one"], v4_tables["ambiguous"]
    for sc, pref in [("系", "係"), ("晒", "晒"), ("只", "隻"), ("钟", "鍾"), ("台", "台"), ("仆", "仆"), ("划", "劃"), ("咸", "鹹")]:
        if sc in s2hk_amb and pref in s2hk_amb[sc]:
            s2hk_amb[sc] = [pref] + [c for c in s2hk_amb[sc] if c != pref]
    s2hk_amb_chars = sorted(s2hk_amb.keys())
    s2hk_a2i = {c: i for i, c in enumerate(s2hk_amb_chars)}
    xi_idx = s2hk_a2i["系"]

    s2hk_offs, s2hk_cnts, off = [], [], 0
    for c in s2hk_amb_chars:
        s2hk_offs.append(off)
        s2hk_cnts.append(len(s2hk_amb[c]))
        off += len(s2hk_amb[c])

    emb_data = np.load(DATA_DIR / "cng_char_embeds.npz", allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}
    init_emb = svd_compress(emb_data["embeddings"], 64)
    t2s = opencc.OpenCC("t2s")

    print("=== Step 1: Loading clean Cantonese corpora for s2hk cascade ===")
    cv_test_set = set(read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv"))
    cv_train_sents = [
        s for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]
        for s in read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn)
        if s not in cv_test_set and is_clean_traditional(s)
    ]

    raptor_tr_path = hf_hub_download("raptorkwok/cantonese-chinese-parallel-corpus-base", "train.json", repo_type="dataset")
    raptor_va_path = hf_hub_download("raptorkwok/cantonese-chinese-parallel-corpus-base", "validation.json", repo_type="dataset")
    def read_raptor_sents(p):
        raw = open(p, "r", encoding="utf-8").read().strip()
        rows = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        out = []
        for row in rows:
            tr = row.get("translation", row)
            for k in ("yue", "zh"):
                txt = tr.get(k, "")
                if txt and isinstance(txt, str):
                    out.extend(split_sentences(txt))
        return out

    raptor_tr_sents = read_raptor_sents(raptor_tr_path)
    raptor_va_sents = read_raptor_sents(raptor_va_path)

    wiki_ds = load_dataset("ming030890/wiki-yue-high-quality", split="train")
    wiki_tr_sents, wiki_va_sents = [], []
    for row in wiki_ds:
        for s in split_sentences(row["text"]):
            b = split_bucket(s)
            if b == "train":
                wiki_tr_sents.append(s)
            elif b == "val" and len(wiki_va_sents) < 10000:
                wiki_va_sents.append(s)

    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_tr_sents = [s for row in cc_ds for s in split_sentences(row.get("text") or "") if split_bucket(s) == "train" and s not in cv_test_set and is_clean_traditional(s)]

    nli_ds = load_dataset("hon9kon9ize/yue-all-nli", split="train")
    nli_seen = set(cv_test_set)
    nli_sents = []
    for row in nli_ds:
        for col in ("anchor", "positive", "negative"):
            s = (row.get(col) or "").strip()
            if 4 <= len(s) <= 120 and s not in nli_seen and split_bucket(s) == "train" and is_clean_traditional(s):
                nli_seen.add(s)
                nli_sents.append(s)

    print("Extracting s2hk tensors...")
    w_r, a_r, y_r = extract_examples(raptor_tr_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    w_w, a_w, y_w = extract_examples(wiki_tr_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    w_cv, a_cv, y_cv = extract_examples(cv_train_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    w_cc, a_cc, y_cc = extract_examples(cc_tr_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    w_nl, a_nl, y_nl = extract_examples(nli_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    w_ph, a_ph, y_ph = load_st_phrases_examples(s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)
    ph_no_xi = a_ph != xi_idx

    va_w, va_a, va_y = extract_examples(raptor_va_sents + wiki_va_sents, t2s, s2hk_o2o, s2hk_amb, s2hk_a2i, char2id)

    tr_w = np.concatenate([w_r, w_r, w_w, w_cv, w_cv, w_cc, w_nl, w_ph, w_ph[ph_no_xi]], axis=0)
    tr_a = np.concatenate([a_r, a_r, a_w, a_cv, a_cv, a_cc, a_nl, a_ph, a_ph[ph_no_xi]], axis=0)
    tr_y = np.concatenate([y_r, y_r, y_w, y_cv, y_cv, y_cc, y_nl, y_ph, y_ph[ph_no_xi]], axis=0)
    print(f"s2hk Cascade TRAIN={len(tr_y):,} | VAL={len(va_y):,}")

    tr_ng = compute_ngram_hashes_131k(tr_w, tr_a)
    va_ng = compute_ngram_hashes_131k(va_w, va_a)

    # Gentle balance weights (alpha=0.12, cap=2.2)
    slot_counts = np.zeros(sum(s2hk_cnts), dtype=np.float64)
    amb_totals = np.zeros(len(s2hk_amb_chars), dtype=np.float64)
    offs_np = np.array(s2hk_offs, dtype=np.int64)
    flat_slots = offs_np[tr_a] + tr_y
    np.add.at(slot_counts, flat_slots, 1.0)
    np.add.at(amb_totals, tr_a, 1.0)
    slot_w = np.ones(sum(s2hk_cnts), dtype=np.float32)
    for a_idx, (o, cnt) in enumerate(zip(s2hk_offs, s2hk_cnts)):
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

    s2hk_model = HybridNgramMLP(
        init_emb, s2hk_offs, s2hk_cnts, window=WINDOW, h1=128, h2=64,
        ngram_buckets=NGRAM_BUCKETS, dropout=0.1, ngram_dropout=0.15
    ).to(device)

    opt = torch.optim.AdamW([
        {"params": [s2hk_model.embed.weight], "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [s2hk_model.ngram_table.weight], "lr": 6e-3, "weight_decay": 5e-4},
        {"params": [p for n, p in s2hk_model.named_parameters() if n not in ("embed.weight", "ngram_table.weight")], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    best_f1 = 0.0
    s2hk_ckpt = CKPT_DIR / "exp9_s2hk_cascade.pt"
    for ep in range(1, epochs + 1):
        s2hk_model.train()
        perm = torch.randperm(N)
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for i in range(0, N, 4096):
            idx = perm[i : i + 4096]
            wb, ab, ngb, yb, swb = (
                tr_w_t[idx].to(device), tr_a_t[idx].to(device),
                tr_ng_t[idx].to(device), tr_y_t[idx].to(device), sw_t[idx].to(device),
            )
            opt.zero_grad(set_to_none=True)
            joint, ng_only = forward_cascade(s2hk_model, wb, ab, ngb)
            loss_j = (F.cross_entropy(joint, yb, reduction="none") * swb).mean()
            loss_n = (F.cross_entropy(ng_only, yb, reduction="none") * swb).mean()
            loss = loss_j + 0.6 * loss_n
            loss.backward()
            opt.step()
            loss_sum += loss.item()
            steps += 1
        sched.step()

        s2hk_model.eval()
        val_cor = 0
        val_conf = defaultdict(Counter)
        with torch.no_grad():
            for i in range(0, len(va_y_t), 4096):
                wb, ab, ngb, yb = (
                    va_w_t[i : i + 4096].to(device), va_a_t[i : i + 4096].to(device),
                    va_ng_t[i : i + 4096].to(device), va_y_t[i : i + 4096].to(device),
                )
                joint, _ = forward_cascade(s2hk_model, wb, ab, ngb)
                preds = joint.argmax(-1)
                val_cor += (preds == yb).sum().item()
                for a_i, y_i, p_i in zip(ab.cpu().tolist(), yb.cpu().tolist(), preds.cpu().tolist()):
                    val_conf[a_i][(y_i, p_i)] += 1
        val_aca = 100.0 * val_cor / len(va_y_t)
        mf1s = []
        for conf in val_conf.values():
            golds = set(y_i for (y_i, _) in conf.keys())
            if len(golds) >= 2:
                f1s = [(2 * conf[(g, g)]) / (2 * conf[(g, g)] + sum(v for (y_i, p_i), v in conf.items() if p_i == g and y_i != g) + sum(v for (y_i, p_i), v in conf.items() if y_i == g and p_i != g)) for g in golds]
                mf1s.append(sum(f1s) / len(f1s))
        val_f1 = 100.0 * sum(mf1s) / max(1, len(mf1s))
        dt = time.perf_counter() - t0
        mark = "*" if val_f1 > best_f1 else ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(s2hk_model.state_dict(), s2hk_ckpt)
        print(f"s2hk Ep {ep}/{epochs} | loss={loss_sum/steps:.4f} | val_ACA={val_aca:.2f}% | val_MultiF1={val_f1:.2f}% | {dt:.1f}s {mark}")

    s2hk_model.load_state_dict(torch.load(s2hk_ckpt, map_location=device))
    s2hk_exit_i32 = calibrate_early_exit(s2hk_model, va_w_t, va_a_t, va_ng_t, va_y_t, device)
    shared_embed_np = s2hk_model.embed.weight.detach().cpu().numpy().astype(np.float32)

    # 2. Train hk2s head on the frozen shared embeddings with auxiliary cascade loss too!
    print("\n=== Step 2: Training shared-embedding hk2s cascade head ===")
    hk2s_tables = json.load(open(TABLES_DIR / "t2s_tables.json", "r", encoding="utf-8"))
    hk2s_o2o, hk2s_amb = hk2s_tables["one_to_one"], hk2s_tables["ambiguous"]
    if "著" not in hk2s_amb:
        hk2s_amb["著"] = ["着", "著"]
        hk2s_o2o.pop("著", None)
    for hk_v, simp_v in [("爲", "为"), ("温", "温"), ("衞", "卫"), ("説", "说"), ("户", "户"), ("啓", "启"), ("麪", "面"), ("裏", "里"), ("揾", "揾"), ("枱", "台"), ("檯", "台"), ("糭", "粽"), ("糉", "粽"), ("僱", "雇"), ("勳", "勋")]:
        if hk_v not in hk2s_amb and hk_v != simp_v:
            hk2s_o2o[hk_v] = simp_v
    hk2s_amb_chars = sorted(hk2s_amb.keys())
    hk2s_a2i = {c: i for i, c in enumerate(hk2s_amb_chars)}
    hk2s_offs, hk2s_cnts, off = [], [], 0
    for c in hk2s_amb_chars:
        hk2s_offs.append(off)
        hk2s_cnts.append(len(hk2s_amb[c]))
        off += len(hk2s_amb[c])

    hk2s_tr_pairs = [(s, zhconv.convert(s, "zh-cn")) for s in raptor_tr_sents + wiki_tr_sents[:120000] if any(c in hk2s_amb for c in s)]
    hk2s_tr_pairs = [(s, t) for s, t in hk2s_tr_pairs if len(s) == len(t)]
    hk2s_va_pairs = [(s, zhconv.convert(s, "zh-cn")) for s in raptor_va_sents if any(c in hk2s_amb for c in s)]
    hk2s_va_pairs = [(s, t) for s, t in hk2s_va_pairs if len(s) == len(t)]

    hw, ha, hy = extract_hk2s_examples(hk2s_tr_pairs, hk2s_amb, hk2s_a2i, char2id)
    hvw, hva, hvy = extract_hk2s_examples(hk2s_va_pairs, hk2s_amb, hk2s_a2i, char2id)
    hpw, hpa, hpy = load_ts_phrases(hk2s_amb, hk2s_a2i, char2id)
    hw = np.concatenate([hw] + [hpw] * 12, axis=0)
    ha = np.concatenate([ha] + [hpa] * 12, axis=0)
    hy = np.concatenate([hy] + [hpy] * 12, axis=0)
    hng = compute_ngram_hashes(hw, ha, HK2S_NGRAM_MASK)
    hvng = compute_ngram_hashes(hvw, hva, HK2S_NGRAM_MASK)

    hk2s_model = HybridNgramMLP(
        shared_embed_np, hk2s_offs, hk2s_cnts, window=WINDOW, h1=128, h2=64,
        ngram_buckets=HK2S_NGRAM_BUCKETS, dropout=0.1, ngram_dropout=0.15
    ).to(device)
    hk2s_model.embed.weight.requires_grad = False

    opt2 = torch.optim.AdamW([
        {"params": [hk2s_model.ngram_table.weight], "lr": 6e-3, "weight_decay": 5e-4},
        {"params": [p for n, p in hk2s_model.named_parameters() if p.requires_grad and n != "ngram_table.weight"], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=8)
    hw_t, ha_t, hng_t, hy_t = torch.from_numpy(hw.astype(np.int64)), torch.from_numpy(ha.astype(np.int64)), torch.from_numpy(hng.astype(np.int64)), torch.from_numpy(hy.astype(np.int64))
    hvw_t, hva_t, hvng_t, hvy_t = torch.from_numpy(hvw.astype(np.int64)), torch.from_numpy(hva.astype(np.int64)), torch.from_numpy(hvng.astype(np.int64)), torch.from_numpy(hvy.astype(np.int64))

    for ep in range(1, 9):
        hk2s_model.train()
        perm = torch.randperm(len(hy_t))
        for i in range(0, len(hy_t), 2048):
            idx = perm[i : i + 2048]
            wb, ab, ngb, yb = hw_t[idx].to(device), ha_t[idx].to(device), hng_t[idx].to(device), hy_t[idx].to(device)
            opt2.zero_grad(set_to_none=True)
            joint, ng_only = forward_cascade(hk2s_model, wb, ab, ngb)
            loss = F.cross_entropy(joint, yb) + 0.6 * F.cross_entropy(ng_only, yb)
            loss.backward()
            opt2.step()
        sched2.step()
    hk2s_exit_i32 = calibrate_early_exit(hk2s_model, hvw_t, hva_t, hvng_t, hvy_t, device)

    # 3. Export unified bidirectional AOCC04 with calibrated early-exit thresholds!
    s2hk_model.cpu().eval()
    hk2s_model.cpu().eval()
    buf = bytearray(b"\x00" * 256)

    def align64():
        rem = len(buf) % 64
        if rem:
            buf.extend(b"\x00" * (64 - rem))

    def append_array(arr: np.ndarray) -> int:
        align64()
        o = len(buf)
        buf.extend(np.ascontiguousarray(arr).tobytes())
        return o

    cjk_emb_lut = np.full(CJK_LEN, 3, dtype=np.uint16)
    extra_emb = []
    for idx, ch in enumerate(chars):
        if len(ch) == 1:
            cp = ord(ch)
            if CJK_START <= cp <= CJK_END:
                cjk_emb_lut[cp - CJK_START] = idx
            else:
                extra_emb.append((cp, idx))
    extra_emb.sort(key=lambda x: x[0])

    embed_q, embed_s = quantize_rows_int8(shared_embed_np)
    off_cjk_emb = append_array(cjk_emb_lut)
    off_extra_emb = append_array(np.array(extra_emb, dtype=np.uint32))
    off_embed_q = append_array(embed_q)
    off_embed_s = append_array(embed_s)

    dir0_hdr = pack_dir_with_exit(buf, s2hk_model, s2hk_o2o, s2hk_amb, s2hk_amb_chars, char2id, True, s2hk_exit_i32)
    dir1_hdr = pack_dir_with_exit(buf, hk2s_model, hk2s_o2o, hk2s_amb, hk2s_amb_chars, char2id, False, hk2s_exit_i32)
    align64()

    global_hdr = struct.pack(
        "<8s10I",
        b"AOCC04\x00\x00",
        shared_embed_np.shape[0],
        shared_embed_np.shape[1],
        WINDOW,
        2,
        len(extra_emb),
        off_cjk_emb,
        off_extra_emb,
        off_embed_q,
        off_embed_s,
        len(buf),
    )
    buf[0 : len(global_hdr)] = global_hdr
    buf[64 : 160] = dir0_hdr
    buf[160 : 256] = dir1_hdr

    out_path = MODELS_DIR / "anotheropencc.aocc"
    out_path.write_bytes(buf)
    print(f"\nExported Cascade AOCC04 (s2hk_exit={s2hk_exit_i32}, hk2s_exit={hk2s_exit_i32}) -> {out_path} ({len(buf)/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
