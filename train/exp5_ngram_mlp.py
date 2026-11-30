#!/usr/bin/env python3
"""
Experiment 5 (Hill-Climb Step 6 — MLP + Hashed N-gram Residual):
Combines:
  1. FastReLUMLP (d=48, 128->64 ReLU) over ±4 model.cng embeddings for unseen/compositional/code-switched context
  2. Hashed local N-gram residual table (7 local n-grams: L1, R1, L1R1, L2L1, R1R2, L3L2L1, R1R2R3)
     into 32,768 buckets x 5 candidates (~160 KB INT8, ~20 ns in Rust!) for exact phrase/proper-noun precision.
  3. Milder class-balance (alpha=0.15) to eliminate false-positive minority over-triggers (like 髮呢幅圖片, 蘇聯繫).
Evaluates on the EXACT same v4 benchmarks (same words.hk 46-group normalizer) for apples-to-apples F1 comparison!
"""

import csv
import hashlib
import importlib.util
import json
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
import torch
import torch.nn as nn
import torch.nn.functional as F
import zhconv
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from prepare_data import BOS_ID, EOS_ID, PAD_ID, WINDOW, tokenize_with_1to1_prepass
from train_exp1 import svd_compress
from exp2_clean_and_train import compute_f1, load_st_phrases_examples, remap_old_dataset
from exp3_data_and_fast_relu import extract_examples, read_cv_tsv_sentences, split_bucket, split_sentences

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

NGRAM_BUCKETS = 32768  # 32768 * 5 bytes = 160 KB in INT8!
NGRAM_MASK = NGRAM_BUCKETS - 1


def compute_ngram_hashes_np(wins: np.ndarray, ambs: np.ndarray) -> np.ndarray:
    """
    Deterministic uint64 multiplicative hash (identical in Python & Rust!).
    wins columns: [L4, L3, L2, L1, R1, R2, R3, R4]
    7 features:
      0: (amb, L1)
      1: (amb, R1)
      2: (amb, L1, R1)
      3: (amb, L2, L1)
      4: (amb, R1, R2)
      5: (amb, L3, L2, L1)
      6: (amb, R1, R2, R3)
    """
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


class HybridNgramMLP(nn.Module):
    def __init__(
        self,
        init_embeds: np.ndarray,
        cand_offsets: list[int],
        cand_counts: list[int],
        window: int = 4,
        h1: int = 128,
        h2: int = 64,
        ngram_buckets: int = NGRAM_BUCKETS,
        dropout: float = 0.1,
        ngram_dropout: float = 0.15,
    ):
        super().__init__()
        self.window = window
        self.embed_dim = init_embeds.shape[1]
        self.total_slots = sum(cand_counts)
        self.max_arity = max(cand_counts)
        self.ngram_dropout = ngram_dropout

        self.embed = nn.Embedding.from_pretrained(
            torch.from_numpy(init_embeds), freeze=False, padding_idx=PAD_ID
        )
        in_dim = (2 * window) * self.embed_dim
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.drop = nn.Dropout(dropout)

        self.out_weight = nn.Parameter(torch.empty(self.total_slots, h2))
        self.out_bias = nn.Parameter(torch.zeros(self.total_slots))
        nn.init.xavier_uniform_(self.out_weight)

        # Hashed N-gram residual logits: [ngram_buckets, max_arity]
        self.ngram_table = nn.Embedding(ngram_buckets, self.max_arity)
        nn.init.zeros_(self.ngram_table.weight)

        num_amb = len(cand_offsets)
        slot_idx = torch.zeros((num_amb, self.max_arity), dtype=torch.long)
        slot_mask = torch.zeros((num_amb, self.max_arity), dtype=torch.bool)
        for a, (off, cnt) in enumerate(zip(cand_offsets, cand_counts)):
            for k in range(cnt):
                slot_idx[a, k] = off + k
                slot_mask[a, k] = True
        self.register_buffer("slot_idx", slot_idx)
        self.register_buffer("slot_mask", slot_mask)

    def forward(self, win_ids: torch.Tensor, amb_ids: torch.Tensor, ng_ids: torch.Tensor) -> torch.Tensor:
        e = self.embed(win_ids)
        x = e.reshape(e.size(0), -1)
        h = self.drop(F.relu(self.fc1(x)))
        h = self.drop(F.relu(self.fc2(h)))

        sidx = self.slot_idx[amb_ids]
        smask = self.slot_mask[amb_ids]
        w = self.out_weight[sidx]
        b = self.out_bias[sidx]
        mlp_logits = torch.einsum("bh,bkh->bk", h, w) + b

        # Sum 7 hashed n-gram residual logits (with feature dropout during training!)
        ng_v = self.ngram_table(ng_ids)  # [B, 7, max_arity]
        if self.training and self.ngram_dropout > 0.0:
            keep = (torch.rand(ng_v.size(0), ng_v.size(1), 1, device=ng_v.device) >= self.ngram_dropout).to(ng_v.dtype)
            ng_v = ng_v * keep
        ng_logits = ng_v.sum(dim=1)  # [B, max_arity]

        logits = mlp_logits + ng_logits
        return logits.masked_fill(~smask, -1e9)


@torch.no_grad()
def predict_hybrid(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id):
    model.eval()
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    amb_set = set(amb.keys())
    all_wins, all_ambs, positions = [], [], []
    for s_idx, (src, _) in enumerate(pairs):
        tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, one_to_one, amb_default, char2id)
        L = len(tok_ids)
        for ci, sc in enumerate(src):
            if sc in amb_set:
                ti = char_to_tok[ci]
                win = []
                for off in range(-WINDOW, WINDOW + 1):
                    if off == 0:
                        continue
                    pos = ti + off
                    if pos < 0:
                        win.append(BOS_ID if pos == -1 else PAD_ID)
                    elif pos >= L:
                        win.append(EOS_ID if pos == L else PAD_ID)
                    else:
                        win.append(tok_ids[pos])
                all_wins.append(win)
                all_ambs.append(amb_char_to_idx[sc])
                positions.append((s_idx, ci, sc))

    w_np = np.array(all_wins, dtype=np.int32)
    a_np = np.array(all_ambs, dtype=np.int32)
    ng_np = compute_ngram_hashes_np(w_np, a_np)

    preds_idx = []
    for i in range(0, len(all_wins), 4096):
        w_t = torch.from_numpy(w_np[i : i + 4096].astype(np.int64)).to(device)
        a_t = torch.from_numpy(a_np[i : i + 4096].astype(np.int64)).to(device)
        ng_t = torch.from_numpy(ng_np[i : i + 4096].astype(np.int64)).to(device)
        preds_idx.extend(model(w_t, a_t, ng_t).argmax(dim=-1).cpu().tolist())

    converted = [[one_to_one.get(c, c) for c in src] for src, _ in pairs]
    for (s_idx, ci, sc), k in zip(positions, preds_idx):
        converted[s_idx][ci] = amb[sc][k]
    return ["".join(c) for c in converted]


def export_aocc03(model, one_to_one, amb, amb_chars, chars, char2id, out_path: Path):
    def quantize_rows_int8(w: np.ndarray):
        max_abs = np.max(np.abs(w), axis=1)
        scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
        return q, scales

    def align64(buf: bytearray):
        rem = len(buf) % 64
        if rem:
            buf.extend(b"\x00" * (64 - rem))

    one_to_one_pop = {k: normalize_popular(v) for k, v in one_to_one.items()}
    cand_offsets, cand_counts, cand_chars = [], [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        for t in amb[c]:
            cand_chars.append(ord(normalize_popular(t)))
        off += len(amb[c])

    embed_w = model.embed.weight.detach().cpu().numpy().astype(np.float32)
    fc1_w = model.fc1.weight.detach().cpu().numpy().astype(np.float32)
    fc1_b = model.fc1.bias.detach().cpu().numpy().astype(np.float32)
    fc2_w = model.fc2.weight.detach().cpu().numpy().astype(np.float32)
    fc2_b = model.fc2.bias.detach().cpu().numpy().astype(np.float32)
    out_w = model.out_weight.detach().cpu().numpy().astype(np.float32)
    out_b = model.out_bias.detach().cpu().numpy().astype(np.float32)
    ng_w = model.ngram_table.weight.detach().cpu().numpy().astype(np.float32)  # [32768, 5]

    embed_q, embed_s = quantize_rows_int8(embed_w)
    fc1_q, fc1_s = quantize_rows_int8(fc1_w)
    fc2_q, fc2_s = quantize_rows_int8(fc2_w)
    out_q, out_s = quantize_rows_int8(out_w)

    # Global symmetric INT8 for ngram_table (only 160 KB!)
    ng_max = float(np.max(np.abs(ng_w)))
    ng_scale = ng_max / 127.0 if ng_max > 1e-8 else 1.0
    ng_q = np.clip(np.round(ng_w / ng_scale), -127, 127).astype(np.int8)

    cjk_conv_lut = np.zeros(CJK_LEN, dtype=np.uint32)
    extra_conv = []
    for s, t in one_to_one_pop.items():
        cp, val = ord(s), ord(t)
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

    amb_default_emb = np.zeros(len(amb_chars), dtype=np.uint16)
    for a_idx, sc in enumerate(amb_chars):
        default_t = amb[sc][0]
        amb_default_emb[a_idx] = char2id.get(default_t, char2id.get(sc, 3))

    amb_meta = np.zeros((len(amb_chars), 2), dtype=np.uint16)
    for a_idx, (o, cnt) in enumerate(zip(cand_offsets, cand_counts)):
        amb_meta[a_idx, 0] = o
        amb_meta[a_idx, 1] = cnt

    buf = bytearray(b"\x00" * 192)  # 192-byte header (64B aligned)

    def append_array(arr: np.ndarray) -> int:
        align64(buf)
        o = len(buf)
        buf.extend(np.ascontiguousarray(arr).tobytes())
        return o

    off_cjk_conv = append_array(cjk_conv_lut)
    off_extra_conv = append_array(np.array(extra_conv, dtype=np.uint32))
    off_cjk_emb = append_array(cjk_emb_lut)
    off_extra_emb = append_array(np.array(extra_emb, dtype=np.uint32))
    off_amb_meta = append_array(amb_meta)
    off_amb_def_emb = append_array(amb_default_emb)
    off_cand_chars = append_array(np.array(cand_chars, dtype=np.uint32))

    off_embed_q = append_array(embed_q)
    off_embed_s = append_array(embed_s)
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
    align64(buf)

    # Magic AOCC03 = ReLU + Hashed N-gram Residual!
    header = struct.pack(
        "<8s31If",
        b"AOCC03\x00\x00",
        embed_w.shape[0],       # 0
        embed_w.shape[1],       # 1
        4,                      # 2
        fc1_w.shape[0],         # 3
        fc2_w.shape[0],         # 4
        len(amb_chars),         # 5
        len(cand_chars),        # 6
        len(extra_conv),        # 7
        len(extra_emb),         # 8
        off_cjk_conv,           # 9
        off_extra_conv,         # 10
        off_cjk_emb,            # 11
        off_extra_emb,          # 12
        off_amb_meta,           # 13
        off_amb_def_emb,        # 14
        off_cand_chars,         # 15
        off_embed_q,            # 16
        off_embed_s,            # 17
        off_fc1_q,              # 18
        off_fc1_s,              # 19
        off_fc1_b,              # 20
        off_fc2_q,              # 21
        off_fc2_s,              # 22
        off_fc2_b,              # 23
        off_out_q,              # 24
        off_out_s,              # 25
        off_out_b,              # 26
        len(buf),               # 27
        ng_w.shape[0],          # 28: ngram_buckets
        ng_w.shape[1],          # 29: max_arity (5)
        off_ng_q,               # 30: off_ng_q
        ng_scale,               # float32 at byte offset 8 + 31*4 = 132
    )
    buf[0 : len(header)] = header
    out_path.write_bytes(buf)
    print(f"Exported AOCC03 (ReLU + Ngram INT8) -> {out_path} ({len(buf):,} bytes = {len(buf)/1048576:.2f} MB)")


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
    init_emb = svd_compress(emb_data["embeddings"], 48)
    t2s = opencc.OpenCC("t2s")

    # Load cached Common Voice + CC100-yue + wiki + raptor + STPhrases
    cv_test_set = set(read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv"))
    cv_train_sents = []
    for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]:
        cv_train_sents.extend([s for s in read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn) if s not in cv_test_set])

    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_train_sents = []
    for row in cc_ds:
        for s in split_sentences(row.get("text") or ""):
            if split_bucket(s) == "train" and s not in cv_test_set:
                cc_train_sents.append(s)

    tr_w0, tr_a0, tr_y0 = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)
    cv_w, cv_a, cv_y = extract_examples(cv_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cc_w, cc_a, cc_y = extract_examples(cc_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)

    tr_w = np.concatenate([tr_w0, cv_w, cv_w, cc_w] + [ph_w] * 5, axis=0)
    tr_a = np.concatenate([tr_a0, cv_a, cv_a, cc_a] + [ph_a] * 5, axis=0)
    tr_y = np.concatenate([tr_y0, cv_y, cv_y, cc_y] + [ph_y] * 5, axis=0)
    print(f"Computing 7 hashed n-grams for {len(tr_y):,} train & {len(va_y):,} val examples...")
    tr_ng = compute_ngram_hashes_np(tr_w, tr_a)
    va_ng = compute_ngram_hashes_np(va_w, va_a)

    # Milder inverse-freq weighting (alpha=0.18, capped at 3.5) -> high precision + high recall!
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
                    slot_w[o + k] = min(3.5, float((tot / c) ** 0.18))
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
        ngram_buckets=NGRAM_BUCKETS, dropout=0.1, ngram_dropout=0.15
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"HybridNgramMLP params: {total_params:,} | Est INT8 size: {total_params/1024:.1f} KB")

    opt = torch.optim.AdamW([
        {"params": [model.embed.weight], "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [model.ngram_table.weight], "lr": 1e-2, "weight_decay": 1e-4},
        {"params": [p for n, p in model.named_parameters() if n not in ("embed.weight", "ngram_table.weight")], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    B = 4096
    best_f1 = 0.0
    ckpt_path = CKPT_DIR / "exp5_hybrid_ngram_mlp.pt"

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
    export_aocc03(model, one_to_one, amb, amb_chars, chars, char2id, MODELS_DIR / "s2hk_v5_hybrid.aocc")

    def load_norm(fn):
        return [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]

    for bname, fn in [
        ("Common Voice 21 yue ASR Test", "cv21_yue_test.jsonl"),
        ("Colloquial Cantonese (raptor_yue)", "raptor_yue_test.jsonl"),
        ("Cantonese Wiki (wiki_yue)", "wiki_yue_test.jsonl"),
        ("Balanced Full-Coverage", "full_coverage_s2hk_test.jsonl"),
    ]:
        pairs = load_norm(fn)
        preds = [normalize_popular(p) for p in predict_hybrid(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id)]
        r = compute_f1(pairs, preds, amb)
        print(f"  Exp 5 {bname:34s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MacroSlotF1={r['macro_slot_f1']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")


if __name__ == "__main__":
    main()
