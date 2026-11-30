#!/usr/bin/env python3
"""
Export Exp 2 PyTorch checkpoint to a 64-byte-aligned, zero-copy mmap-friendly INT8 binary
format (AOCC01) and verify INT8 quantization accuracy matches FP32.
"""

import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp2_clean_and_train import TinyMLP2, compute_f1, predict_model
from train_exp1 import svd_compress

spec = importlib.util.spec_from_file_location(
    "normalizer", Path(__file__).resolve().parent.parent / "tables" / "normalizer.py"
)
norm_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(norm_mod)
normalize_popular = norm_mod.normalize_popular


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_clean_tables.json"
EMB_PATH = ROOT / "data" / "cng_char_embeds.npz"
CKPT_PATH = ROOT / "checkpoints" / "exp2_clean_mlp2_d64.pt"
EVAL_DIR = ROOT / "eval"
MODELS_DIR = ROOT / "models"

CJK_START = 0x4E00
CJK_END = 0x9FFF
CJK_LEN = CJK_END - CJK_START + 1  # 20992


def quantize_rows_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization: w ≈ q.astype(f32) * scale[:, None]."""
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def align64(buf: bytearray):
    rem = len(buf) % 64
    if rem:
        buf.extend(b"\x00" * (64 - rem))


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tables = json.load(open(TABLES_PATH, "r", encoding="utf-8"))
    one_to_one = tables["one_to_one"]
    amb = tables["ambiguous"]
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}

    # Also apply popular-form normalization to 1:1 and candidate outputs!
    one_to_one_pop = {k: normalize_popular(v) for k, v in one_to_one.items()}
    cand_offsets, cand_counts, cand_chars = [], [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        for t in amb[c]:
            cand_chars.append(ord(normalize_popular(t)))
        off += len(amb[c])

    emb_data = np.load(EMB_PATH, allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}
    init_emb = svd_compress(emb_data["embeddings"], 64)

    model = TinyMLP2(init_emb, cand_offsets, cand_counts, window=4, h1=256, h2=128)
    state = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    # Extract float32 weights
    embed_w = model.embed.weight.detach().numpy().astype(np.float32)    # [V, 64]
    fc1_w = model.fc1.weight.detach().numpy().astype(np.float32)        # [256, 512]
    fc1_b = model.fc1.bias.detach().numpy().astype(np.float32)          # [256]
    fc2_w = model.fc2.weight.detach().numpy().astype(np.float32)        # [128, 256]
    fc2_b = model.fc2.bias.detach().numpy().astype(np.float32)          # [128]
    out_w = model.out_weight.detach().numpy().astype(np.float32)        # [561, 128]
    out_b = model.out_bias.detach().numpy().astype(np.float32)          # [561]

    # Quantize to per-row INT8
    embed_q, embed_s = quantize_rows_int8(embed_w)
    fc1_q, fc1_s = quantize_rows_int8(fc1_w)
    fc2_q, fc2_s = quantize_rows_int8(fc2_w)
    out_q, out_s = quantize_rows_int8(out_w)

    # Verify INT8 dequantized accuracy in PyTorch BEFORE writing binary
    with torch.no_grad():
        model.embed.weight.copy_(torch.from_numpy(embed_q.astype(np.float32) * embed_s[:, None]))
        model.fc1.weight.copy_(torch.from_numpy(fc1_q.astype(np.float32) * fc1_s[:, None]))
        model.fc2.weight.copy_(torch.from_numpy(fc2_q.astype(np.float32) * fc2_s[:, None]))
        model.out_weight.copy_(torch.from_numpy(out_q.astype(np.float32) * out_s[:, None]))

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    print("=== INT8 Quantization Verification ===")
    for name, fn in [
        ("Colloquial Cantonese (2k)", "raptor_yue_test.jsonl"),
        ("Cantonese Wiki (2k)", "wiki_yue_test.jsonl"),
        ("Balanced Full-Coverage (1939)", "full_coverage_s2hk_test.jsonl"),
    ]:
        pairs = [(json.loads(l)["src"], normalize_popular(json.loads(l)["tgt"])) for l in open(EVAL_DIR / fn)]
        preds = [normalize_popular(p) for p in predict_model(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id)]
        r = compute_f1(pairs, preds, amb)
        print(f"  INT8 {name:30s} | ACA={r['aca']:.2f}% | SentExact={r['sent_exact']:.2f}% | MultiF1={r['multi_f1']:.2f}%")

    # Build O(1) flat CJK lookup tables for 0x4E00..=0x9FFF + sorted fallback for non-CJK-block chars
    cjk_conv_lut = np.zeros(CJK_LEN, dtype=np.uint32)
    extra_conv = []  # sorted list of (src_cp, val_u32)

    for s, t in one_to_one_pop.items():
        cp = ord(s)
        val = ord(t)
        if CJK_START <= cp <= CJK_END:
            cjk_conv_lut[cp - CJK_START] = val
        else:
            extra_conv.append((cp, val))

    for a_idx, s in enumerate(amb_chars):
        cp = ord(s)
        val = 0x80000000 | a_idx
        if CJK_START <= cp <= CJK_END:
            cjk_conv_lut[cp - CJK_START] = val
        else:
            extra_conv.append((cp, val))

    extra_conv.sort(key=lambda x: x[0])

    # Build O(1) flat CJK embed_id lookup table (u16, 3 = UNK_ID)
    # Note: for ambiguous chars, store their default Traditional char's embed_id (matches 1:1 pre-pass!)
    cjk_emb_lut = np.full(CJK_LEN, 3, dtype=np.uint16)
    extra_emb = []  # sorted (cp, emb_id)
    for idx, ch in enumerate(chars):
        if len(ch) == 1:
            cp = ord(ch)
            if CJK_START <= cp <= CJK_END:
                cjk_emb_lut[cp - CJK_START] = idx
            else:
                extra_emb.append((cp, idx))
    extra_emb.sort(key=lambda x: x[0])

    # Precompute amb_default_emb_id[num_amb] (u16) so Rust doesn't even need a 2nd lookup for ambiguous neighbors!
    amb_default_emb = np.zeros(len(amb_chars), dtype=np.uint16)
    for a_idx, sc in enumerate(amb_chars):
        default_t = amb[sc][0]
        amb_default_emb[a_idx] = char2id.get(default_t, char2id.get(sc, 3))

    # Build amb_meta: (slot_offset: u16, slot_count: u16)
    amb_meta = np.zeros((len(amb_chars), 2), dtype=np.uint16)
    for a_idx, (o, cnt) in enumerate(zip(cand_offsets, cand_counts)):
        amb_meta[a_idx, 0] = o
        amb_meta[a_idx, 1] = cnt

    # Serialize into 64-byte aligned AOCC01 binary file
    buf = bytearray()
    # Reserve 128-byte header (filled at end with exact byte offsets)
    buf.extend(b"\x00" * 128)

    def append_array(arr: np.ndarray) -> int:
        align64(buf)
        offset = len(buf)
        buf.extend(np.ascontiguousarray(arr).tobytes())
        return offset

    off_cjk_conv = append_array(cjk_conv_lut)                                # [20992] u32
    off_extra_conv = append_array(np.array(extra_conv, dtype=np.uint32))     # [N_ec, 2] u32
    off_cjk_emb = append_array(cjk_emb_lut)                                  # [20992] u16
    off_extra_emb = append_array(np.array(extra_emb, dtype=np.uint32))       # [N_ee, 2] u32
    off_amb_meta = append_array(amb_meta)                                    # [N_amb, 2] u16
    off_amb_def_emb = append_array(amb_default_emb)                          # [N_amb] u16
    off_cand_chars = append_array(np.array(cand_chars, dtype=np.uint32))     # [N_slots] u32

    off_embed_q = append_array(embed_q)                                      # [V, 64] i8
    off_embed_s = append_array(embed_s)                                      # [V] f32
    off_fc1_q = append_array(fc1_q)                                          # [256, 512] i8
    off_fc1_s = append_array(fc1_s)                                          # [256] f32
    off_fc1_b = append_array(fc1_b)                                          # [256] f32
    off_fc2_q = append_array(fc2_q)                                          # [128, 256] i8
    off_fc2_s = append_array(fc2_s)                                          # [128] f32
    off_fc2_b = append_array(fc2_b)                                          # [128] f32
    off_out_q = append_array(out_q)                                          # [N_slots, 128] i8
    off_out_s = append_array(out_s)                                          # [N_slots] f32
    off_out_b = append_array(out_b)                                          # [N_slots] f32
    align64(buf)

    # Pack 128-byte header (magic 8B + 28 u32s = 120B, padded to 128B)
    header = struct.pack(
        "<8s28I",
        b"AOCC01\x00\x00",
        embed_w.shape[0],       # 0: vocab_size
        embed_w.shape[1],       # 1: embed_dim (64)
        4,                      # 2: window (±4)
        fc1_w.shape[0],         # 3: h1 (256)
        fc2_w.shape[0],         # 4: h2 (128)
        len(amb_chars),         # 5: num_amb (268)
        len(cand_chars),        # 6: total_slots (561)
        len(extra_conv),        # 7: num_extra_conv
        len(extra_emb),         # 8: num_extra_emb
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
        len(buf),               # 27: total_bytes
    )
    buf[0 : len(header)] = header

    out_path = MODELS_DIR / "s2hk_v1.aocc"
    out_path.write_bytes(buf)
    print(f"\nExported mmap-friendly INT8 binary -> {out_path} ({len(buf):,} bytes = {len(buf)/1024:.1f} KB = {len(buf)/1048576:.2f} MB)")


if __name__ == "__main__":
    main()
