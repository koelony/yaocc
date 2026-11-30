#!/usr/bin/env python3
"""
Experiment 3 (Hill-Climb Step 5 — Better Data + Faster ReLU Architecture):
1. Adds Common Voice 21 yue & zh-HK validated transcripts (zero audio!) + indiejoseph/cc100-yue
   (23.6 MB pure text) to fix weak semantic characters (系, 晒, 布, 周, 制, 表, 只, 向, 里, 钟, 台, 干).
2. Reserves Common Voice 21 `transcript/yue/test.tsv` as a brand-new real ASR eval benchmark
   (strictly deduplicated out of training!).
3. Switches from SiLU (256->128) to ReLU (128->64) -> 4x fewer MACs, 0 exp() calls,
   smaller .aocc file (~1.25 MB), targeting >3.5M chars/sec in Rust NEON INT8 (beating BOTH OpenCC & zhconv!).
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

from prepare_data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    WINDOW,
    tokenize_with_1to1_prepass,
)
from train_exp1 import svd_compress
from exp2_clean_and_train import (
    compute_f1,
    load_st_phrases_examples,
    predict_model,
    remap_old_dataset,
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


def split_bucket(text: str) -> str:
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 10:
        return "test"
    elif h < 20:
        return "val"
    return "train"


def split_sentences(text: str) -> list[str]:
    sents = re.split(r"(?<=[。！？\n])", text)
    out = []
    for s in sents:
        s = s.strip()
        if 4 <= len(s) <= 120:
            cjk = sum(1 for c in s if 0x4E00 <= ord(c) <= 0x9FFF)
            if cjk >= 3:
                out.append(s)
    return out


class FastReLUMLP(nn.Module):
    """Ultra-fast 2-layer ReLU MLP (512 -> 128 -> 64 -> candidate heads) for >4M chars/sec in Rust NEON INT8."""

    def __init__(
        self,
        init_embeds: np.ndarray,
        cand_offsets: list[int],
        cand_counts: list[int],
        window: int = 4,
        h1: int = 128,
        h2: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window = window
        self.embed_dim = init_embeds.shape[1]
        self.total_slots = sum(cand_counts)
        self.max_arity = max(cand_counts)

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

        num_amb = len(cand_offsets)
        slot_idx = torch.zeros((num_amb, self.max_arity), dtype=torch.long)
        slot_mask = torch.zeros((num_amb, self.max_arity), dtype=torch.bool)
        for a, (off, cnt) in enumerate(zip(cand_offsets, cand_counts)):
            for k in range(cnt):
                slot_idx[a, k] = off + k
                slot_mask[a, k] = True
        self.register_buffer("slot_idx", slot_idx)
        self.register_buffer("slot_mask", slot_mask)

    def forward(self, win_ids: torch.Tensor, amb_ids: torch.Tensor) -> torch.Tensor:
        e = self.embed(win_ids)
        x = e.reshape(e.size(0), -1)
        h = self.drop(F.relu(self.fc1(x)))
        h = self.drop(F.relu(self.fc2(h)))

        sidx = self.slot_idx[amb_ids]
        smask = self.slot_mask[amb_ids]
        w = self.out_weight[sidx]
        b = self.out_bias[sidx]
        logits = torch.einsum("bh,bkh->bk", h, w) + b
        return logits.masked_fill(~smask, -1e9)


def read_cv_tsv_sentences(repo_id: str, filename: str) -> list[str]:
    path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    sents = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            s = (row.get("sentence") or "").strip()
            if 4 <= len(s) <= 120:
                cjk = sum(1 for c in s if 0x4E00 <= ord(c) <= 0x9FFF)
                if cjk >= 3:
                    sents.append(s)
    return list(dict.fromkeys(sents))  # unique preserving order


def extract_examples(sents, t2s, one_to_one, amb, amb_char_to_idx, char2id):
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    wins, ambs, ys = [], [], []
    for raw_tgt in sents:
        tgt = normalize_popular(raw_tgt)
        src = t2s.convert(tgt)
        if len(src) != len(tgt):
            continue
        amb_pos = []
        for i, (sc, tc) in enumerate(zip(src, tgt)):
            if sc in amb and tc in amb[sc]:
                amb_pos.append((i, amb_char_to_idx[sc], amb[sc].index(tc)))
        if not amb_pos:
            continue
        tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, one_to_one, amb_default, char2id)
        L = len(tok_ids)
        for ci, a_idx, c_idx in amb_pos:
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
            wins.append(win)
            ambs.append(a_idx)
            ys.append(c_idx)
    return (
        np.array(wins, dtype=np.int32),
        np.array(ambs, dtype=np.int32),
        np.array(ys, dtype=np.int16),
    )


def export_aocc_relu(model, one_to_one, amb, amb_chars, chars, char2id, out_path: Path):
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

    embed_q, embed_s = quantize_rows_int8(embed_w)
    fc1_q, fc1_s = quantize_rows_int8(fc1_w)
    fc2_q, fc2_s = quantize_rows_int8(fc2_w)
    out_q, out_s = quantize_rows_int8(out_w)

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

    buf = bytearray(b"\x00" * 128)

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
    align64(buf)

    # Magic AOCC02 = ReLU activation!
    header = struct.pack(
        "<8s28I",
        b"AOCC02\x00\x00",
        embed_w.shape[0],
        embed_w.shape[1],
        4,
        fc1_w.shape[0],
        fc2_w.shape[0],
        len(amb_chars),
        len(cand_chars),
        len(extra_conv),
        len(extra_emb),
        off_cjk_conv,
        off_extra_conv,
        off_cjk_emb,
        off_extra_emb,
        off_amb_meta,
        off_amb_def_emb,
        off_cand_chars,
        off_embed_q,
        off_embed_s,
        off_fc1_q,
        off_fc1_s,
        off_fc1_b,
        off_fc2_q,
        off_fc2_s,
        off_fc2_b,
        off_out_q,
        off_out_s,
        off_out_b,
        len(buf),
    )
    buf[0 : len(header)] = header
    out_path.write_bytes(buf)
    print(f"Exported AOCC02 (ReLU INT8) -> {out_path} ({len(buf):,} bytes = {len(buf)/1048576:.2f} MB)")


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    old_tables = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    clean_tables = json.load(open(TABLES_DIR / "s2hk_clean_tables.json", "r", encoding="utf-8"))

    # Rebuild clean tables from raw s2hk_tables.json using the 46 words.hk-grounded safe groups
    # (keeping all 11 context-sensitive pairs distinct for contextual disambiguation!)
    t2s_tmp = opencc.OpenCC("t2s")
    one_to_one = {}
    amb = {}
    for s, t in old_tables["one_to_one"].items():
        tc = normalize_popular(t)
        if tc != s:
            one_to_one[s] = tc
    for s, cands in old_tables["ambiguous"].items():
        if t2s_tmp.convert(s) != s:
            continue  # skip pure-Traditional keys so mixed-script Trad stays untouched
        dedup = []
        for t in cands:
            tc = normalize_popular(t)
            if tc not in dedup:
                dedup.append(tc)
        if len(dedup) == 1:
            if dedup[0] != s:
                one_to_one[s] = dedup[0]
        elif len(dedup) > 1:
            amb[s] = dedup

    with open(TABLES_DIR / "s2hk_v4_tables.json", "w", encoding="utf-8") as f:
        json.dump({"one_to_one": one_to_one, "ambiguous": amb}, f, ensure_ascii=False, indent=2)
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}
    print(f"v4 Clean S2HK tables (46 safe groups, 11 contextual kept): 1:1={len(one_to_one)}, 1:N={len(amb)}, slots={sum(len(v) for v in amb.values())}")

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

    # 1. Load Common Voice 21 yue & zh-HK pure-text transcripts (ZERO audio!)
    print("Downloading Common Voice 21 yue & zh-HK pure-text TSVs (zero audio)...")
    cv_yue_test = read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", "transcript/yue/test.tsv")
    cv_test_set = set(cv_yue_test)
    # Save CV yue test set for eval!
    cv_eval_pairs = []
    for s in cv_yue_test[:2000]:
        tgt = normalize_popular(s)
        src = t2s.convert(tgt)
        if len(src) == len(tgt) and any(c in amb for c in src):
            cv_eval_pairs.append((src, tgt))
    with open(EVAL_DIR / "cv21_yue_test.jsonl", "w", encoding="utf-8") as f:
        for src, tgt in cv_eval_pairs:
            f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
    print(f"  Saved {len(cv_eval_pairs)} Common Voice 21 yue ASR test sents -> eval/cv21_yue_test.jsonl")

    cv_train_sents = []
    for fn in ["transcript/yue/validated_sentences.tsv", "transcript/zh-HK/validated_sentences.tsv"]:
        ss = read_cv_tsv_sentences("ming030890/common_voice_21_0_yue", fn)
        cv_train_sents.extend([s for s in ss if s not in cv_test_set])
    print(f"  Common Voice 21 train sents (deduped from test): {len(cv_train_sents):,}")

    # 2. Load indiejoseph/cc100-yue (23.6 MB pure Cantonese web text, train bucket only!)
    print("Downloading indiejoseph/cc100-yue (23.6 MB pure text)...")
    cc_ds = load_dataset("indiejoseph/cc100-yue", split="train")
    cc_train_sents = []
    for row in cc_ds:
        txt = row.get("text") or ""
        for s in split_sentences(txt):
            if split_bucket(s) == "train" and s not in cv_test_set:
                cc_train_sents.append(s)
    print(f"  CC100-yue train sents: {len(cc_train_sents):,}")

    # 3. Combine with existing wiki-yue + raptor + STPhrases
    tr_w0, tr_a0, tr_y0 = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)

    print("Extracting Common Voice + CC100-yue tensors...")
    cv_w, cv_a, cv_y = extract_examples(cv_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    cc_w, cc_a, cc_y = extract_examples(cc_train_sents, t2s, one_to_one, amb, amb_char_to_idx, char2id)
    print(f"  CV21 examples={len(cv_y):,} (x2) | CC100-yue examples={len(cc_y):,} | STPhrases={len(ph_y):,} (x5)")

    tr_w = np.concatenate([tr_w0, cv_w, cv_w, cc_w] + [ph_w] * 5, axis=0)
    tr_a = np.concatenate([tr_a0, cv_a, cv_a, cc_a] + [ph_a] * 5, axis=0)
    tr_y = np.concatenate([tr_y0, cv_y, cv_y, cc_y] + [ph_y] * 5, axis=0)
    print(f"TOTAL Exp 3 TRAIN examples: {len(tr_y):,} | VAL: {len(va_y):,}")

    # Inverse-frequency weighting per ambiguous char (alpha=0.35, capped at 5.0)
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
                    slot_w[o + k] = min(5.0, float((tot / c) ** 0.35))
    sw = slot_w[flat_slots]
    sw = (sw / sw.mean()).astype(np.float32)

    tr_w_t = torch.from_numpy(tr_w.astype(np.int64))
    tr_a_t = torch.from_numpy(tr_a.astype(np.int64))
    tr_y_t = torch.from_numpy(tr_y.astype(np.int64))
    sw_t = torch.from_numpy(sw)

    va_w_t = torch.from_numpy(va_w.astype(np.int64))
    va_a_t = torch.from_numpy(va_a.astype(np.int64))
    va_y_t = torch.from_numpy(va_y.astype(np.int64))

    model = FastReLUMLP(init_emb, cand_offsets, cand_counts, window=WINDOW, h1=128, h2=64, dropout=0.1).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"FastReLUMLP params: {total_params:,} | Est INT8 size: {total_params/1024:.1f} KB")

    opt = torch.optim.AdamW([
        {"params": [model.embed.weight], "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [p for n, p in model.named_parameters() if n != "embed.weight"], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    B = 4096
    best_f1 = 0.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "exp4_v4_fast_relu_d48.pt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N)
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for i in range(0, N, B):
            idx = perm[i : i + B]
            wb, ab, yb, swb = tr_w_t[idx].to(device), tr_a_t[idx].to(device), tr_y_t[idx].to(device), sw_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(model(wb, ab), yb, reduction="none") * swb).mean()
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
                wb, ab, yb = va_w_t[i : i + 4096].to(device), va_a_t[i : i + 4096].to(device), va_y_t[i : i + 4096].to(device)
                preds = model(wb, ab).argmax(dim=-1)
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

    # Load best, export AOCC02 ReLU INT8 binary, and evaluate across all 4 benchmarks!
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    export_aocc_relu(model, one_to_one, amb, amb_chars, chars, char2id, MODELS_DIR / "s2hk_v4_fast.aocc")

    s2hk = opencc.OpenCC("s2hk")

    def load_norm(fn):
        return [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]

    for bname, fn in [
        ("Common Voice 21 yue ASR Test", "cv21_yue_test.jsonl"),
        ("Colloquial Cantonese (raptor_yue)", "raptor_yue_test.jsonl"),
        ("Cantonese Wiki (wiki_yue)", "wiki_yue_test.jsonl"),
        ("Balanced Full-Coverage", "full_coverage_s2hk_test.jsonl"),
    ]:
        pairs = load_norm(fn)
        print(f"\n=== {bname} ({len(pairs)} sents) ===")
        for sname, preds in [
            ("OpenCC (s2hk)", [normalize_popular(s2hk.convert(s)) for s, _ in pairs]),
            ("zhconv (zh-hk)", [normalize_popular(zhconv.convert(s, "zh-hk")) for s, _ in pairs]),
            ("Exp 3 (FastReLU)", [normalize_popular(p) for p in predict_model(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id)]),
        ]:
            r = compute_f1(pairs, preds, amb)
            print(f"  {sname:18s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MacroSlotF1={r['macro_slot_f1']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")


if __name__ == "__main__":
    main()
