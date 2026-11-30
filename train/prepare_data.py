#!/usr/bin/env python3
"""
Prepare leak-free train & val datasets for S2HK disambiguation from:
  1. ming030890/wiki-yue-high-quality (80% train / 10% val hash buckets; 10% test strictly excluded)
  2. raptorkwok/cantonese-chinese-parallel-corpus-base (train.json & validation.json; test.json excluded)

Applies the 1:1 deterministic pre-pass BEFORE tokenizing context, so ~95% of surrounding
characters land directly in model.cng's high-resolution Traditional Cantonese embedding space!
"""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import opencc
from datasets import load_dataset
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_tables.json"
EMB_PATH = ROOT / "data" / "cng_char_embeds.npz"
OUT_DIR = ROOT / "data"

WINDOW = 4  # ±4 tokens -> 9 positions total (4 left, center, 4 right)
MAX_POOL = 24  # sample up to 24 sentence tokens for fast mean-pool

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
ENG_ID = 4
NUM_ID = 5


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


def tokenize_with_1to1_prepass(
    src: str,
    one_to_one: dict[str, str],
    amb_default: dict[str, str],
    char2id: dict[str, int],
) -> tuple[list[int], list[int]]:
    """
    Tokenize `src` into compact token IDs where:
      - Contiguous ASCII letters -> single ENG_ID token
      - Contiguous ASCII digits  -> single NUM_ID token
      - 1:1 Simplified chars     -> converted to Traditional BEFORE lookup!
      - Ambiguous chars          -> looked up via their default Traditional char (or self)
    Returns:
      tok_ids: list of token IDs
      char_to_tok: mapping from original character index i -> token index in tok_ids
    """
    tok_ids: list[int] = []
    char_to_tok: list[int] = []
    n = len(src)
    i = 0
    while i < n:
        ch = src[i]
        if ch.isascii() and ch.isalpha():
            tok_idx = len(tok_ids)
            tok_ids.append(ENG_ID)
            while i < n and src[i].isascii() and src[i].isalpha():
                char_to_tok.append(tok_idx)
                i += 1
        elif ch.isascii() and ch.isdigit():
            tok_idx = len(tok_ids)
            tok_ids.append(NUM_ID)
            while i < n and src[i].isascii() and src[i].isdigit():
                char_to_tok.append(tok_idx)
                i += 1
        else:
            mapped = one_to_one.get(ch)
            if mapped is None:
                mapped = amb_default.get(ch, ch)
            tid = char2id.get(mapped, char2id.get(ch, UNK_ID))
            char_to_tok.append(len(tok_ids))
            tok_ids.append(tid)
            i += 1
    return tok_ids, char_to_tok


def extract_examples_from_pairs(
    pairs: list[tuple[str, str]],
    one_to_one: dict[str, str],
    amb: dict[str, list[str]],
    amb_char_to_idx: dict[str, int],
    char2id: dict[str, int],
):
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    windows = []
    pools = []
    amb_ids = []
    labels = []

    for src, tgt in pairs:
        if len(src) != len(tgt):
            continue
        # Quick check for any ambiguous char
        amb_positions = []
        for i, (sc, tc) in enumerate(zip(src, tgt)):
            if sc in amb:
                cands = amb[sc]
                if tc in cands:
                    amb_positions.append((i, amb_char_to_idx[sc], cands.index(tc)))
        if not amb_positions:
            continue

        tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, one_to_one, amb_default, char2id)
        L = len(tok_ids)

        # Build fixed-length sentence pool IDs (up to MAX_POOL tokens, padded with PAD_ID)
        if L <= MAX_POOL:
            pool_arr = tok_ids + [PAD_ID] * (MAX_POOL - L)
        else:
            step = L / MAX_POOL
            pool_arr = [tok_ids[int(k * step)] for k in range(MAX_POOL)]

        for char_i, amb_idx, cand_idx in amb_positions:
            ti = char_to_tok[char_i]
            win = []
            for off in range(-WINDOW, WINDOW + 1):
                if off == 0:
                    continue  # exclude center (already encoded by amb_idx)
                pos = ti + off
                if pos < 0:
                    win.append(BOS_ID if pos == -1 else PAD_ID)
                elif pos >= L:
                    win.append(EOS_ID if pos == L else PAD_ID)
                else:
                    win.append(tok_ids[pos])
            windows.append(win)
            pools.append(pool_arr)
            amb_ids.append(amb_idx)
            labels.append(cand_idx)

    return (
        np.array(windows, dtype=np.int32),
        np.array(pools, dtype=np.int32),
        np.array(amb_ids, dtype=np.int32),
        np.array(labels, dtype=np.int16),
    )


def load_raptor_split(filename: str, t2s) -> list[tuple[str, str]]:
    path = hf_hub_download(
        repo_id="raptorkwok/cantonese-chinese-parallel-corpus-base",
        filename=filename,
        repo_type="dataset",
    )
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        rows = json.loads(raw) if raw.startswith("[") else [json.loads(l) for l in raw.splitlines() if l.strip()]
    pairs = []
    for row in rows:
        tr = row.get("translation", row)
        for key in ("yue", "zh"):
            text = tr.get(key, "")
            if not text or not isinstance(text, str):
                continue
            for sent in split_sentences(text):
                simp = t2s.convert(sent)
                if len(simp) == len(sent):
                    pairs.append((simp, sent))
    return pairs


def main():
    tables = json.load(open(TABLES_PATH, "r", encoding="utf-8"))
    one_to_one = tables["one_to_one"]
    amb = tables["ambiguous"]
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}

    emb_data = np.load(EMB_PATH, allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}

    t2s = opencc.OpenCC("t2s")

    print("Loading raptorkwok train.json & validation.json...")
    raptor_train = load_raptor_split("train.json", t2s)
    raptor_val = load_raptor_split("validation.json", t2s)
    print(f"  raptor_train={len(raptor_train):,} sents, raptor_val={len(raptor_val):,} sents")

    # Oversample colloquial Cantonese 2x relative to formal Wiki so colloquial priors are strong
    train_pairs = list(raptor_train) * 2
    val_pairs = list(raptor_val)

    print("Loading ming030890/wiki-yue-high-quality (train & val buckets only)...")
    ds = load_dataset("ming030890/wiki-yue-high-quality", split="train")
    wiki_train_cnt = 0
    wiki_val_cnt = 0
    for row in ds:
        for sent in split_sentences(row["text"]):
            b = split_bucket(sent)
            if b == "test":
                continue  # STRICTLY EXCLUDED
            simp = t2s.convert(sent)
            if len(simp) != len(sent):
                continue
            if b == "train":
                train_pairs.append((simp, sent))
                wiki_train_cnt += 1
            elif b == "val" and wiki_val_cnt < 10000:
                val_pairs.append((simp, sent))
                wiki_val_cnt += 1
    print(f"  wiki_train={wiki_train_cnt:,} sents, wiki_val={wiki_val_cnt:,} sents")

    # Also add punctuation-stripped copies of 15% of train_pairs for ASR/keyboard robustness
    rng = np.random.default_rng(42)
    punct_re = re.compile(r"[，。！？、；：「」『』（）《》,\.!\?;:\(\)]")
    aug_pairs = []
    for idx in rng.choice(len(train_pairs), size=min(80000, len(train_pairs) // 6), replace=False):
        s, t = train_pairs[idx]
        s2 = punct_re.sub("", s)
        t2 = punct_re.sub("", t)
        if len(s2) == len(t2) and len(s2) >= 4:
            aug_pairs.append((s2, t2))
    train_pairs.extend(aug_pairs)
    print(f"  added {len(aug_pairs):,} punctuation-stripped ASR-style sents")

    print("Extracting training tensors...")
    tr_w, tr_p, tr_a, tr_y = extract_examples_from_pairs(
        train_pairs, one_to_one, amb, amb_char_to_idx, char2id
    )
    print(f"  TRAIN examples: {len(tr_y):,} (windows={tr_w.shape})")

    print("Extracting validation tensors...")
    va_w, va_p, va_a, va_y = extract_examples_from_pairs(
        val_pairs, one_to_one, amb, amb_char_to_idx, char2id
    )
    print(f"  VAL examples  : {len(va_y):,}")

    np.savez(OUT_DIR / "train_s2hk.npz", windows=tr_w, pools=tr_p, amb_ids=tr_a, labels=tr_y)
    np.savez(OUT_DIR / "val_s2hk.npz", windows=va_w, pools=va_p, amb_ids=va_a, labels=va_y)
    print("Saved train_s2hk.npz and val_s2hk.npz!")


if __name__ == "__main__":
    main()
