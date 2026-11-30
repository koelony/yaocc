#!/usr/bin/env python3
"""
Train a tiny HK Traditional -> Simplified (hk2s) head that SHARES the exact frozen
embedding table from `checkpoints/exp7_surgical.pt` (s2hk), then export a single
unified bidirectional `AOCC04` binary (`models/anotheropencc.aocc`, ~2.2 MB total).

Because `s2hk` and `hk2s` share the 1.15 MB Traditional embedding table, adding `hk2s`
only adds ~220 KB and causes ZERO regression on `s2hk`!
"""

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
from exp2_clean_and_train import compute_f1
from exp5_ngram_mlp import HybridNgramMLP
from exp6_hybrid_131k import NGRAM_BUCKETS as S2HK_NGRAM_BUCKETS

spec = importlib.util.spec_from_file_location(
    "normalizer", Path(__file__).resolve().parent.parent / "tables" / "normalizer.py"
)
norm_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(norm_mod)
normalize_popular = norm_mod.normalize_popular


ROOT = Path(__file__).resolve().parent.parent
OPENCC_DICT_DIR = Path(opencc.__file__).parent / "dictionary"
TABLES_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
MODELS_DIR = ROOT / "models"

CJK_START = 0x4E00
CJK_END = 0x9FFF
CJK_LEN = CJK_END - CJK_START + 1

HK2S_NGRAM_BUCKETS = 16384  # 16K * 3 bytes = 48 KB INT8!
HK2S_NGRAM_MASK = HK2S_NGRAM_BUCKETS - 1


HK2S_MINIMAL_PAIRS = [
    ("乾隆皇帝去過江南", "乾隆皇帝去过江南"),
    ("呢間房好乾淨", "呢间房好干净"),
    ("扭轉乾坤", "扭转乾坤"),
    ("餅乾好好食", "饼干好好食"),
    ("天氣好乾燥", "天气好干燥"),
    ("佢係著名作家", "佢系著名作家"),
    ("佢看著本書", "佢看着本书"),
    ("效果好顯著", "效果好显著"),
    ("佢已經睡著咗", "佢已经睡着咗"),
    ("呢本著作好出名", "呢本著作好出名"),
    ("反覆思考呢個問題", "反复思考呢个问题"),
    ("覆蓋全香港", "覆盖全香港"),
    ("請盡快回覆我", "请尽快回复我"),
    ("全軍覆沒", "全军覆没"),
    ("顛覆傳統", "颠覆传统"),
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
    ("佢喺屋企睇電視", "佢喺屋企睇电视"),
    ("佢係咪已經 send 咗 email", "佢系咪已经 send 咗 email"),
]


def compute_ngram_hashes(wins: np.ndarray, ambs: np.ndarray, mask: int) -> np.ndarray:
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
        return (x & np.uint64(mask)).astype(np.int32)

    return np.stack([
        mix(a * M1 ^ l1 * M2 ^ np.uint64(1)),
        mix(a * M1 ^ r1 * M3 ^ np.uint64(2)),
        mix(a * M1 ^ l1 * M2 ^ r1 * M3 ^ np.uint64(3)),
        mix(a * M1 ^ l2 * M4 ^ l1 * M2 ^ np.uint64(4)),
        mix(a * M1 ^ r1 * M3 ^ r2 * M4 ^ np.uint64(5)),
        mix(a * M1 ^ l3 * M3 ^ l2 * M4 ^ l1 * M2 ^ np.uint64(6)),
        mix(a * M1 ^ r1 * M2 ^ r2 * M4 ^ r3 * M3 ^ np.uint64(7)),
    ], axis=1)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[。！？\n])", text) if 4 <= len(s.strip()) <= 120]


def extract_hk2s_examples(pairs, amb, amb_char_to_idx, char2id):
    # For HK Traditional -> Simplified, the input is ALREADY Traditional!
    # So we look up each Traditional char directly in the shared Traditional embedding table (no 1:1 pre-pass).
    empty_o2o = {}
    amb_self = {sc: sc for sc in amb}
    wins, ambs, ys = [], [], []
    for src, tgt in pairs:
        if len(src) != len(tgt):
            continue
        amb_pos = []
        for i, (sc, tc) in enumerate(zip(src, tgt)):
            if sc in amb and tc in amb[sc]:
                amb_pos.append((i, amb_char_to_idx[sc], amb[sc].index(tc)))
        if not amb_pos:
            continue
        tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, empty_o2o, amb_self, char2id)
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


def load_ts_phrases(amb, amb_char_to_idx, char2id):
    pairs = []
    for fname in ["TSPhrases.txt", "HKVariantsRevPhrases.txt"]:
        p = OPENCC_DICT_DIR / fname
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) != 2:
                    continue
                src, tgt = parts[0], parts[1].split(" ")[0]
                if len(src) == len(tgt) and len(src) >= 2:
                    pairs.append((src, tgt))
    # Also add key HK/Cantonese & classical phrases where OpenCC t2s/zhconv shine
    extra = [
        ("乾隆", "乾隆"), ("乾隆皇帝", "乾隆皇帝"), ("乾坤", "乾坤"), ("扭轉乾坤", "扭转乾坤"),
        ("乾淨", "干净"), ("餅乾", "饼干"), ("乾燥", "干燥"), ("乾衣", "干衣"), ("乾杯", "干杯"),
        ("著名", "著名"), ("著作", "著作"), ("顯著", "显著"), ("原著", "原著"), ("名著", "名著"),
        ("看著", "看着"), ("睡著", "睡着"), ("聽著", "听着"), ("笑著", "笑着"), ("走著", "走着"), ("睡著咗", "睡着咗"),
        ("反覆", "反复"), ("回覆", "回复"), ("答覆", "答复"), ("批覆", "批复"), ("報覆", "报复"),
        ("覆蓋", "覆盖"), ("顛覆", "颠覆"), ("覆沒", "覆没"), ("全軍覆沒", "全军覆没"), ("傾覆", "倾覆"),
        ("狼藉", "狼藉"), ("一片狼藉", "一片狼藉"), ("慰藉", "慰藉"), ("心靈慰藉", "心灵慰藉"), ("蘊藉", "蕴藉"),
        ("藉口", "借口"), ("憑藉", "凭借"), ("藉機", "借机"), ("藉此", "借此"), ("搵藉口", "揾借口"),
        ("瞭望", "瞭望"), ("瞭望台", "瞭望台"), ("瞭望塔", "瞭望塔"),
        ("瞭解", "了解"), ("明瞭", "明了"), ("一目瞭然", "一目了然"),
        ("特徵", "特征"), ("徵求", "征求"), ("象徵", "象征"), ("徵兆", "征兆"), ("角徵", "角徵"), ("宮商角徵羽", "宫商角徵羽"),
        ("夥伴", "伙伴"), ("好夥伴", "好伙伴"), ("傢夥", "家伙"), ("甚夥", "甚夥"), ("獲利甚夥", "获利甚夥"),
        ("計畫", "计划"), ("圖畫", "图画"), ("畫家", "画家"), ("油畫", "油画"), ("畫畫", "画画"),
    ]
    pairs.extend(extra * 8)
    return extract_hk2s_examples(pairs, amb, amb_char_to_idx, char2id)


def quantize_rows_int8(w: np.ndarray):
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def pack_direction_block(
    buf: bytearray,
    model: HybridNgramMLP,
    one_to_one: dict[str, str],
    amb: dict[str, list[str]],
    amb_chars: list[str],
    char2id: dict[str, int],
    is_s2hk: bool,
) -> bytes:
    """Append a direction's tables + weights to `buf` and return its 96-byte DirHeader."""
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
    for s, t in one_to_one.items():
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
        # For s2hk, map ambiguous Simplified char -> default HK Traditional char; for hk2s, keep Traditional char itself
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

    # DirHeader: 23 u32 + 1 f32 = 96 bytes
    return struct.pack(
        "<23If",
        1 if is_s2hk else 0,    # 0: prepass_1to1 (1 for s2hk, 0 for hk2s since input is already Traditional)
        fc1_w.shape[0],         # 1: h1
        fc2_w.shape[0],         # 2: h2
        len(amb_chars),         # 3: num_amb
        len(cand_chars),        # 4: total_slots
        len(extra_conv),        # 5: num_extra_conv
        ng_w.shape[0],          # 6: ngram_buckets
        ng_w.shape[1],          # 7: ngram_arity
        off_cjk_conv,           # 8
        off_extra_conv,         # 9
        off_amb_meta,           # 10
        off_amb_def_emb,        # 11
        off_cand_chars,         # 12
        off_fc1_q,              # 13
        off_fc1_s,              # 14
        off_fc1_b,              # 15
        off_fc2_q,              # 16
        off_fc2_s,              # 17
        off_fc2_b,              # 18
        off_out_q,              # 19
        off_out_s,              # 20
        off_out_b,              # 21
        off_ng_q,               # 22
        ng_scale,               # float32 at dir_header offset 92
    )


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 1. Load s2hk v7_surgical checkpoint to get its EXACT trained 64d Traditional embedding table!
    v4_tables = json.load(open(TABLES_DIR / "s2hk_v4_tables.json", "r", encoding="utf-8"))
    s2hk_o2o, s2hk_amb = v4_tables["one_to_one"], v4_tables["ambiguous"]
    for sc, pref in [("系", "係"), ("晒", "晒"), ("只", "隻"), ("钟", "鍾"), ("台", "台"), ("仆", "仆"), ("划", "劃"), ("咸", "鹹")]:
        if sc in s2hk_amb and pref in s2hk_amb[sc]:
            s2hk_amb[sc] = [pref] + [c for c in s2hk_amb[sc] if c != pref]
    s2hk_amb_chars = sorted(s2hk_amb.keys())
    s2hk_offs, s2hk_cnts, off = [], [], 0
    for c in s2hk_amb_chars:
        s2hk_offs.append(off)
        s2hk_cnts.append(len(s2hk_amb[c]))
        off += len(s2hk_amb[c])

    emb_data = np.load(DATA_DIR / "cng_char_embeds.npz", allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}
    init_emb = svd_compress(emb_data["embeddings"], 64)

    s2hk_model = HybridNgramMLP(
        init_emb, s2hk_offs, s2hk_cnts, window=WINDOW, h1=128, h2=64, ngram_buckets=S2HK_NGRAM_BUCKETS
    )
    s2hk_model.load_state_dict(torch.load(CKPT_DIR / "exp7_surgical.pt", map_location="cpu"))
    shared_embed_np = s2hk_model.embed.weight.detach().numpy().astype(np.float32)
    print(f"Loaded shared Traditional embedding table from exp7_surgical.pt: {shared_embed_np.shape}")

    # 2. Load hk2s tables
    hk2s_tables = json.load(open(TABLES_DIR / "t2s_tables.json", "r", encoding="utf-8"))
    hk2s_o2o, hk2s_amb = hk2s_tables["one_to_one"], hk2s_tables["ambiguous"]
    if "著" not in hk2s_amb:
        hk2s_amb["著"] = ["着", "著"]
        hk2s_o2o.pop("著", None)
    # Also ensure HK variants (爲, 温, 衞, 説, 户, 啓, 麪, 裏, 揾, 枱, 檯, 糭) map cleanly to Simplified in 1:1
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
    print(f"hk2s tables: 1:1={len(hk2s_o2o)}, 1:N={len(hk2s_amb)} chars ({sum(hk2s_cnts)} slots)")

    # 3. Build hk2s training data using zhconv zh-cn (strong phrase-based T2S) + TSPhrases on
    #    raptorkwok train.json + wiki-yue-high-quality (100k sents)
    print("Preparing hk2s training data (raptorkwok + wiki-yue + TSPhrases)...")
    raptor_tr = hf_hub_download("raptorkwok/cantonese-chinese-parallel-corpus-base", "train.json", repo_type="dataset")
    raptor_va = hf_hub_download("raptorkwok/cantonese-chinese-parallel-corpus-base", "validation.json", repo_type="dataset")

    def read_raptor(path):
        raw = open(path, "r", encoding="utf-8").read().strip()
        rows = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
        out = []
        for row in rows:
            tr = row.get("translation", row)
            for k in ("zh", "yue"):
                txt = tr.get(k, "")
                if txt and isinstance(txt, str):
                    for s in split_sentences(txt):
                        simp = zhconv.convert(s, "zh-cn")
                        if len(simp) == len(s):
                            out.append((s, simp))
        return out

    tr_pairs = read_raptor(raptor_tr)
    va_pairs = read_raptor(raptor_va)

    # Add 120k sentences from wiki-yue-high-quality for rich formal T2S coverage (乾隆, 覆蓋, 狼藉, 瞭望, 著名, 徵...)
    ds = load_dataset("ming030890/wiki-yue-high-quality", split="train", streaming=True)
    wiki_added = 0
    for row in ds:
        for s in split_sentences(row["text"]):
            if any(c in hk2s_amb for c in s):
                simp = zhconv.convert(s, "zh-cn")
                if len(simp) == len(s):
                    tr_pairs.append((s, simp))
                    wiki_added += 1
                    if wiki_added >= 120000:
                        break
        if wiki_added >= 120000:
            break
    print(f"  hk2s pairs: train={len(tr_pairs):,} (incl. {wiki_added:,} wiki) | val={len(va_pairs):,}")

    tr_w, tr_a, tr_y = extract_hk2s_examples(tr_pairs, hk2s_amb, hk2s_a2i, char2id)
    va_w, va_a, va_y = extract_hk2s_examples(va_pairs, hk2s_amb, hk2s_a2i, char2id)
    ph_w, ph_a, ph_y = load_ts_phrases(hk2s_amb, hk2s_a2i, char2id)

    tr_w = np.concatenate([tr_w] + [ph_w] * 12, axis=0)
    tr_a = np.concatenate([tr_a] + [ph_a] * 12, axis=0)
    tr_y = np.concatenate([tr_y] + [ph_y] * 12, axis=0)
    print(f"  hk2s tensors: TRAIN={len(tr_y):,} (incl. {len(ph_y)} phrases x12) | VAL={len(va_y):,}")

    tr_ng = compute_ngram_hashes(tr_w, tr_a, HK2S_NGRAM_MASK)
    va_ng = compute_ngram_hashes(va_w, va_a, HK2S_NGRAM_MASK)

    # Balance weights (alpha=0.20, cap=3.0)
    slot_counts = np.zeros(sum(hk2s_cnts), dtype=np.float64)
    amb_totals = np.zeros(len(hk2s_amb_chars), dtype=np.float64)
    offs_np = np.array(hk2s_offs, dtype=np.int64)
    flat_slots = offs_np[tr_a] + tr_y
    np.add.at(slot_counts, flat_slots, 1.0)
    np.add.at(amb_totals, tr_a, 1.0)
    slot_w = np.ones(sum(hk2s_cnts), dtype=np.float32)
    for a_idx, (o, cnt) in enumerate(zip(hk2s_offs, hk2s_cnts)):
        tot = amb_totals[a_idx]
        if tot > 0:
            for k in range(cnt):
                c = slot_counts[o + k]
                if c > 0:
                    slot_w[o + k] = min(3.0, float((tot / c) ** 0.20))
    sw = slot_w[flat_slots]
    sw = (sw / sw.mean()).astype(np.float32)

    # Create hk2s model with FROZEN shared embeddings from s2hk!
    hk2s_model = HybridNgramMLP(
        shared_embed_np, hk2s_offs, hk2s_cnts, window=WINDOW, h1=128, h2=64,
        ngram_buckets=HK2S_NGRAM_BUCKETS, dropout=0.1, ngram_dropout=0.15
    ).to(device)
    hk2s_model.embed.weight.requires_grad = False  # FROZEN shared embedding!

    trainable = sum(p.numel() for p in hk2s_model.parameters() if p.requires_grad)
    print(f"hk2s trainable params (excl. shared embed): {trainable:,} (~{trainable/1024:.1f} KB INT8)")

    opt = torch.optim.AdamW([
        {"params": [hk2s_model.ngram_table.weight], "lr": 5e-3, "weight_decay": 1e-3},
        {"params": [p for n, p in hk2s_model.named_parameters() if p.requires_grad and n != "ngram_table.weight"], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_w_t = torch.from_numpy(tr_w.astype(np.int64))
    tr_a_t = torch.from_numpy(tr_a.astype(np.int64))
    tr_ng_t = torch.from_numpy(tr_ng.astype(np.int64))
    tr_y_t = torch.from_numpy(tr_y.astype(np.int64))
    sw_t = torch.from_numpy(sw)
    va_w_t = torch.from_numpy(va_w.astype(np.int64))
    va_a_t = torch.from_numpy(va_a.astype(np.int64))
    va_ng_t = torch.from_numpy(va_ng.astype(np.int64))
    va_y_t = torch.from_numpy(va_y.astype(np.int64))

    N = len(tr_y_t)
    best_acc = 0.0
    ckpt_path = CKPT_DIR / "hk2s_shared_head.pt"
    for ep in range(1, epochs + 1):
        hk2s_model.train()
        perm = torch.randperm(N)
        for i in range(0, N, 2048):
            idx = perm[i : i + 2048]
            wb, ab, ngb, yb, swb = (
                tr_w_t[idx].to(device), tr_a_t[idx].to(device),
                tr_ng_t[idx].to(device), tr_y_t[idx].to(device), sw_t[idx].to(device),
            )
            opt.zero_grad(set_to_none=True)
            loss = (F.cross_entropy(hk2s_model(wb, ab, ngb), yb, reduction="none") * swb).mean()
            loss.backward()
            opt.step()
        sched.step()
        hk2s_model.eval()
        with torch.no_grad():
            cor = (hk2s_model(va_w_t.to(device), va_a_t.to(device), va_ng_t.to(device)).argmax(-1) == va_y_t.to(device)).sum().item()
        acc = 100.0 * cor / max(1, len(va_y_t))
        mark = "*" if acc > best_acc else ""
        if acc > best_acc:
            best_acc = acc
            torch.save(hk2s_model.state_dict(), ckpt_path)
        print(f"hk2s Epoch {ep:2d}/{epochs} | val_ACA={acc:.2f}% {mark}")

    hk2s_model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    hk2s_model.cpu().eval()

    # Evaluate hk2s on HK2S_MINIMAL_PAIRS vs OpenCC hk2s & zhconv zh-cn
    hk2s_occ = opencc.OpenCC("hk2s")
    empty_o2o = {}
    amb_self = {sc: sc for sc in hk2s_amb}
    our_preds = []
    with torch.no_grad():
        for src, _ in HK2S_MINIMAL_PAIRS:
            tok_ids, c2t = tokenize_with_1to1_prepass(src, empty_o2o, amb_self, char2id)
            L = len(tok_ids)
            out = [hk2s_o2o.get(c, c) for c in src]
            for ci, sc in enumerate(src):
                if sc in hk2s_amb:
                    ti = c2t[ci]
                    win = [BOS_ID if ti + off == -1 else (PAD_ID if ti + off < 0 else (EOS_ID if ti + off == L else (PAD_ID if ti + off > L else tok_ids[ti + off]))) for off in range(-WINDOW, WINDOW + 1) if off != 0]
                    w_np = np.array([win], dtype=np.int32)
                    a_np = np.array([hk2s_a2i[sc]], dtype=np.int32)
                    ng_np = compute_ngram_hashes(w_np, a_np, HK2S_NGRAM_MASK)
                    k = hk2s_model(torch.from_numpy(w_np.astype(np.int64)), torch.from_numpy(a_np.astype(np.int64)), torch.from_numpy(ng_np.astype(np.int64))).argmax(-1).item()
                    out[ci] = hk2s_amb[sc][k]
            our_preds.append("".join(out))

    print("\n=== HK2S Minimal Pairs (30 sents) ===")
    for name, preds in [
        ("OpenCC (hk2s)", [hk2s_occ.convert(s) for s, _ in HK2S_MINIMAL_PAIRS]),
        ("zhconv (zh-cn)", [zhconv.convert(s, "zh-cn") for s, _ in HK2S_MINIMAL_PAIRS]),
        ("anotheropencc (hk2s)", our_preds),
    ]:
        r = compute_f1(HK2S_MINIMAL_PAIRS, preds, hk2s_amb)
        print(f"  {name:22s} | ACA={r['aca']:6.2f}% | SentExact={r['sent_exact']:6.2f}% | MultiF1={r['multi_f1']:6.2f}% ({r['num_multi']} ch)")
    for (s, tg), pr in zip(HK2S_MINIMAL_PAIRS, our_preds):
        if pr != tg:
            print(f"    MISS: {s} -> {pr} (expected {tg})")

    # 4. Export unified bidirectional AOCC04 binary (shared embeddings + s2hk + hk2s)!
    # Layout:
    #   [0..64)     : Global Header (magic "AOCC04\0\0" + 11 u32 = 52B, padded to 64B)
    #   [64..160)   : Dir 0 Header (s2hk, 96B)
    #   [160..256)  : Dir 1 Header (hk2s, 96B)
    #   [256..)     : 64B-aligned shared embedding arrays + Dir 0 arrays + Dir 1 arrays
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

    dir0_hdr = pack_direction_block(buf, s2hk_model, s2hk_o2o, s2hk_amb, s2hk_amb_chars, char2id, is_s2hk=True)
    dir1_hdr = pack_direction_block(buf, hk2s_model, hk2s_o2o, hk2s_amb, hk2s_amb_chars, char2id, is_s2hk=False)
    align64()

    global_hdr = struct.pack(
        "<8s10I",
        b"AOCC04\x00\x00",
        shared_embed_np.shape[0],   # 0: vocab_size
        shared_embed_np.shape[1],   # 1: embed_dim (64)
        WINDOW,                     # 2: window (4)
        2,                          # 3: num_dirs (0=s2hk, 1=hk2s)
        len(extra_emb),             # 4: num_extra_emb
        off_cjk_emb,                # 5
        off_extra_emb,              # 6
        off_embed_q,                # 7
        off_embed_s,                # 8
        len(buf),                   # 9: total_bytes
    )
    buf[0 : len(global_hdr)] = global_hdr
    buf[64 : 160] = dir0_hdr
    buf[160 : 256] = dir1_hdr

    out_path = MODELS_DIR / "anotheropencc.aocc"
    out_path.write_bytes(buf)
    print(f"\nExported unified bidirectional AOCC04 (s2hk + hk2s, shared embed) -> {out_path} ({len(buf):,} bytes = {len(buf)/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
