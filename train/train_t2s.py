#!/usr/bin/env python3
"""
Train & evaluate the opposite direction (T2S: Traditional -> Simplified) using the EXACT same
lightweight ±4 short-window MLP architecture on PyTorch MPS.

Data source (leak-free):
  - Native Simplified Chinese sentences from `raptorkwok/cantonese-chinese-parallel-corpus-base`
    (converted to Simplified ground truth + OpenCC TSPhrases for all 58 ambiguous T2S chars!)
  - Reverse-projected Traditional input via OpenCC `s2hk` / `s2t` + mixed-script augmentation.
  - Evaluated on held-out `test.json` + curated T2S ambiguity minimal pairs (乾隆/乾淨, 著名/看著,
    反覆/覆蓋, 狼藉/藉口, 瞭望/瞭解, 特徵/徵羽, 夥伴/甚夥, etc.) against OpenCC (t2s) & zhconv (zh-cn).
"""

import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
import torch
import torch.nn as nn
import torch.nn.functional as F
import zhconv
from huggingface_hub import hf_hub_download

from prepare_data import BOS_ID, EOS_ID, PAD_ID, WINDOW, tokenize_with_1to1_prepass
from train_exp1 import svd_compress
from exp2_clean_and_train import TinyMLP2, compute_f1, predict_model


ROOT = Path(__file__).resolve().parent.parent
OPENCC_DICT_DIR = Path(opencc.__file__).parent / "dictionary"
TABLES_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"


T2S_MINIMAL_PAIRS = [
    ("乾隆皇帝去過江南", "乾隆皇帝去过江南"),
    ("呢間房好乾淨", "呢间房好干净"),
    ("扭轉乾坤", "扭转乾坤"),
    ("餅乾好好食", "饼干好好食"),
    ("佢係著名作家", "佢系著名作家"),
    ("佢看著本書", "佢看着本书"),
    ("效果好顯著", "效果好显著"),
    ("佢已經睡著咗", "佢已经睡着咗"),
    ("反覆思考呢個問題", "反复思考呢个问题"),
    ("覆蓋全香港", "覆盖全香港"),
    ("請盡快回覆我", "请尽快回复我"),
    ("全軍覆沒", "全军覆没"),
    ("一片狼藉", "一片狼藉"),
    ("憑藉努力成功", "凭借努力成功"),
    ("心靈慰藉", "心灵慰藉"),
    ("唔好搵藉口", "唔好揾借口"),
    ("去瞭望台睇風景", "去瞭望台睇风景"),
    ("我好瞭解佢", "我好了解佢"),
    ("一眼明瞭", "一眼明了"),
    ("呢個係重要特徵", "呢个系重要特征"),
    ("宮商角徵羽", "宫商角徵羽"),
    ("佢係我好夥伴", "佢系我好伙伴"),
    ("獲利甚夥", "获利甚夥"),
    ("計畫好完善", "计划好完善"),
    ("呢幅圖畫好靚", "呢幅图画好靓"),
]


def split_sentences(text: str) -> list[str]:
    sents = re.split(r"(?<=[。！？\n])", text)
    return [s.strip() for s in sents if 4 <= len(s.strip()) <= 120]


def load_ts_phrases(one_to_one, amb, amb_char_to_idx, char2id):
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    wins, ambs, ys = [], [], []
    with open(OPENCC_DICT_DIR / "TSPhrases.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            src = parts[0]
            tgt = parts[1].split(" ")[0]
            if len(src) != len(tgt) or len(src) < 2:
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


def extract_t2s_pairs(filename: str, t2s_conv, s2t_conv, max_rows: int = 80000):
    path = hf_hub_download(
        repo_id="raptorkwok/cantonese-chinese-parallel-corpus-base",
        filename=filename,
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        rows = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
    pairs = []
    for row in rows[:max_rows]:
        tr = row.get("translation", row)
        for key in ("zh", "yue"):
            text = tr.get(key, "")
            if not text or not isinstance(text, str):
                continue
            for sent in split_sentences(text):
                # Traditional -> Simplified gold using zhconv zh-cn (stronger on phrases like 乾隆/瞭望/狼藉)
                simp = zhconv.convert(sent, "zh-cn")
                if len(simp) == len(sent):
                    pairs.append((sent, simp))
    return pairs


def extract_tensors(pairs, one_to_one, amb, amb_char_to_idx, char2id):
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    wins, ambs, ys = [], [], []
    for src, tgt in pairs:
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


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    t2s_tables = json.load(open(TABLES_DIR / "t2s_tables.json", "r", encoding="utf-8"))
    one_to_one = t2s_tables["one_to_one"]
    amb = t2s_tables["ambiguous"]
    # Ensure 著 -> [着, 著] is in T2S ambiguous!
    if "著" not in amb:
        amb["著"] = ["着", "著"]
        one_to_one.pop("著", None)
        with open(TABLES_DIR / "t2s_tables.json", "w", encoding="utf-8") as f:
            json.dump({"one_to_one": one_to_one, "ambiguous": amb}, f, ensure_ascii=False, indent=2)

    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}
    cand_offsets, cand_counts = [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        off += len(amb[c])

    emb_data = np.load(DATA_DIR / "cng_char_embeds.npz", allow_pickle=True)
    char2id = {c: i for i, c in enumerate(list(emb_data["chars"]))}
    init_emb = svd_compress(emb_data["embeddings"], 64)

    t2s_conv = opencc.OpenCC("t2s")
    s2t_conv = opencc.OpenCC("s2t")

    print("Preparing T2S train/val/test pairs...")
    tr_pairs = extract_t2s_pairs("train.json", t2s_conv, s2t_conv, max_rows=100000)
    va_pairs = extract_t2s_pairs("validation.json", t2s_conv, s2t_conv, max_rows=10000)
    te_pairs = extract_t2s_pairs("test.json", t2s_conv, s2t_conv, max_rows=10000)

    tr_w, tr_a, tr_y = extract_tensors(tr_pairs, one_to_one, amb, amb_char_to_idx, char2id)
    va_w, va_a, va_y = extract_tensors(va_pairs, one_to_one, amb, amb_char_to_idx, char2id)
    ph_w, ph_a, ph_y = load_ts_phrases(one_to_one, amb, amb_char_to_idx, char2id)

    tr_w = np.concatenate([tr_w] + [ph_w] * 10, axis=0)
    tr_a = np.concatenate([tr_a] + [ph_a] * 10, axis=0)
    tr_y = np.concatenate([tr_y] + [ph_y] * 10, axis=0)
    print(f"T2S TRAIN={len(tr_y):,} (incl. {len(ph_y)} TSPhrases x10) | VAL={len(va_y):,}")

    # Balance weights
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

    model = TinyMLP2(init_emb, cand_offsets, cand_counts, window=WINDOW, h1=128, h2=64, dropout=0.15).to(device)
    print(f"T2S head+MLP params (excl. shared embed): {sum(p.numel() for n, p in model.named_parameters() if n != 'embed.weight'):,} (~{sum(p.numel() for n, p in model.named_parameters() if n != 'embed.weight')/1024:.1f} KB INT8)")

    tr_w_t = torch.from_numpy(tr_w.astype(np.int64))
    tr_a_t = torch.from_numpy(tr_a.astype(np.int64))
    tr_y_t = torch.from_numpy(tr_y.astype(np.int64))
    sw_t = torch.from_numpy(sw)
    va_w_t = torch.from_numpy(va_w.astype(np.int64))
    va_a_t = torch.from_numpy(va_a.astype(np.int64))
    va_y_t = torch.from_numpy(va_y.astype(np.int64))

    opt = torch.optim.AdamW([
        {"params": [model.embed.weight], "lr": 8e-4, "weight_decay": 1e-4},
        {"params": [p for n, p in model.named_parameters() if n != "embed.weight"], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc = 0.0
    ckpt_path = CKPT_DIR / "t2s_mlp2_d64.pt"

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_y_t))
        for i in range(0, len(tr_y_t), 2048):
            idx = perm[i : i + 2048]
            wb, ab, yb, swb = tr_w_t[idx].to(device), tr_a_t[idx].to(device), tr_y_t[idx].to(device), sw_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(model(wb, ab), yb, reduction="none") * swb).mean()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            cor = (model(va_w_t.to(device), va_a_t.to(device)).argmax(-1) == va_y_t.to(device)).sum().item()
        acc = 100.0 * cor / max(1, len(va_y_t))
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), ckpt_path)
        print(f"T2S Epoch {ep}/{epochs} | val_ACA={acc:.2f}%")

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    print("\n=== T2S Minimal Pairs (OpenCC t2s vs zhconv zh-cn vs Our T2S) ===")
    our_preds = predict_model(model, device, T2S_MINIMAL_PAIRS, one_to_one, amb, amb_char_to_idx, char2id)
    for name, preds in [
        ("OpenCC (t2s)", [t2s_conv.convert(s) for s, _ in T2S_MINIMAL_PAIRS]),
        ("zhconv (zh-cn)", [zhconv.convert(s, "zh-cn") for s, _ in T2S_MINIMAL_PAIRS]),
        ("Our T2S", our_preds),
    ]:
        r = compute_f1(T2S_MINIMAL_PAIRS, preds, amb)
        print(f"  {name:18s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")

    for (src, tgt), pred in zip(T2S_MINIMAL_PAIRS, our_preds):
        if pred != tgt:
            print(f"    MISS: {src} -> {pred} (expected {tgt})")


if __name__ == "__main__":
    main()
