#!/usr/bin/env python3
"""
Extract single-character CJK + punctuation + special embeddings from Turtle Keyboard's
model.cng (KBLM_INT8_V3) into a clean numpy archive for fast PyTorch MPS training.
"""

import json
import struct
from pathlib import Path
import numpy as np


import os
import sys

CNG_PATH = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("CNG_PATH", "model.cng"))
OUT_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(CNG_PATH, "rb") as f:
        magic = f.read(8)
        assert magic.startswith(b"KBLM03"), f"Unexpected magic: {magic}"
        hdr_len = struct.unpack("<I", f.read(4))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))

        # Parse vocab
        f.seek(hdr["vocab_offset"])
        raw_vocab = f.read(hdr["vocab_bytes"])
        pos = 0
        tokens = []
        flags = []
        while pos < len(raw_vocab):
            ln = raw_vocab[pos]
            fl = raw_vocab[pos + 1]
            pos += 2
            tok = raw_vocab[pos : pos + ln].decode("utf-8", errors="replace")
            pos += ln
            tokens.append(tok)
            flags.append(fl)
        assert len(tokens) == hdr["vocab_size"]

        payload_off = hdr["payload_offset"]

        def read_int8_row(meta):
            shape = meta["shape"]
            f.seek(payload_off + meta["offset"])
            q = np.frombuffer(f.read(meta["bytes"]), dtype=np.int8).reshape(shape)
            f.seek(payload_off + meta["scale_offset"])
            s = np.frombuffer(f.read(meta["scale_bytes"]), dtype=np.float16).astype(np.float32)
            return q.astype(np.float32) * s[:, None]

        def read_fp16(meta):
            f.seek(payload_off + meta["offset"])
            return np.frombuffer(f.read(meta["bytes"]), dtype=np.float16).astype(np.float32).reshape(meta["shape"])

        embed_head = read_int8_row(hdr["tensors"]["embed_head"])       # [8192, 160]
        embed_tail = read_int8_row(hdr["tensors"]["embed_tail"])       # [28672, 64]
        tail_proj = read_fp16(hdr["tensors"]["tail_proj.weight"])      # [160, 64]

    print(f"Loaded embed_head {embed_head.shape}, norm mean={np.linalg.norm(embed_head, axis=1).mean():.3f}")
    print(f"Loaded embed_tail {embed_tail.shape}, norm mean={np.linalg.norm(embed_tail, axis=1).mean():.3f}")
    embed_tail_160 = embed_tail @ tail_proj.T
    print(f"Projected embed_tail_160 {embed_tail_160.shape}, norm mean={np.linalg.norm(embed_tail_160, axis=1).mean():.3f}")

    # Build compact single-char vocabulary:
    # 0=[PAD], 1=[BOS], 2=[EOS], 3=[UNK], 4=[ENG], 5=[NUM], then all single-char tokens from model.cng
    special = ["[PAD]", "[BOS]", "[EOS]", "[UNK]", "[ENG]", "[NUM]"]
    char_list = list(special)
    vecs = []

    # Map special tokens
    tok2id = {t: i for i, t in enumerate(tokens)}
    for sp in special:
        if sp in tok2id and tok2id[sp] < 8192:
            vecs.append(embed_head[tok2id[sp]])
        else:
            vecs.append(np.zeros(160, dtype=np.float32))

    # Average top 200 English words for [ENG] vector!
    eng_ids = [i for i, fl in enumerate(flags) if fl == 1 and i < 8192][:200]
    if eng_ids:
        vecs[4] = embed_head[eng_ids].mean(axis=0)
    # Average digits '0'-'9' for [NUM] vector
    num_ids = [tok2id[d] for d in "0123456789" if d in tok2id]
    if num_ids:
        num_vecs = [embed_head[i] if i < 8192 else embed_tail_160[i - 8192] for i in num_ids]
        vecs[5] = np.mean(num_vecs, axis=0)

    seen = set(special)
    head_count = 0
    tail_count = 0
    for idx, tok in enumerate(tokens):
        if len(tok) == 1 and tok not in seen:
            seen.add(tok)
            char_list.append(tok)
            if idx < 8192:
                vecs.append(embed_head[idx])
                head_count += 1
            else:
                vecs.append(embed_tail_160[idx - 8192])
                tail_count += 1

    emb_matrix = np.stack(vecs, axis=0).astype(np.float32)  # [V, 160]
    print(f"Extracted char vocab V={len(char_list)} (head={head_count}, tail={tail_count}), shape={emb_matrix.shape}")

    # Quick semantic sanity check: nearest neighbors of 係 and 頭髮's 頭
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True) + 1e-8
    normed = emb_matrix / norms
    c2i = {c: i for i, c in enumerate(char_list)}
    for probe in ["係", "頭", "鞋", "太", "水"]:
        if probe in c2i:
            sims = normed @ normed[c2i[probe]]
            top = np.argsort(-sims)[1:7]
            print(f"  NN({probe}): " + ", ".join(f"{char_list[j]}({sims[j]:.2f})" for j in top))

    np.savez_compressed(
        OUT_DIR / "cng_char_embeds.npz",
        chars=np.array(char_list, dtype=object),
        embeddings=emb_matrix,
    )
    print(f"Saved -> {OUT_DIR / 'cng_char_embeds.npz'}")


if __name__ == "__main__":
    main()
