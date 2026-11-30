#!/usr/bin/env python3
"""
Unified F1 evaluation harness comparing OpenCC, zhconv, and our checkpoints
across all 3 S2HK benchmarks + Mixed-Script test.

Reports:
  - ACA (Micro Ambiguous Char Accuracy)
  - Macro-F1 (all observed candidate slots)
  - Multi-Sense Macro-F1 (strictly across ambiguous chars that have >=2 senses in the test set,
    so a majority-class predictor gets penalized heavily!)
  - Per-char F1 breakdown for key Cantonese/HK chars (系, 晒, 台, 着, 里, 只, 面, 干, 发, 后, 钟, 冲)
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
import torch
import zhconv

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from prepare_data import BOS_ID, EOS_ID, PAD_ID, tokenize_with_1to1_prepass
from train_exp1 import TinyDisambiguator, svd_compress


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_tables.json"
EMB_PATH = ROOT / "data" / "cng_char_embeds.npz"
EVAL_DIR = ROOT / "eval"
CKPT_DIR = ROOT / "checkpoints"


def compute_f1_metrics(
    pairs: list[tuple[str, str]],
    preds: list[str],
    amb: dict[str, list[str]],
):
    amb_set = set(amb.keys())
    # Per-char confusion: counts[sc][(gold, pred)] += 1
    counts = defaultdict(Counter)
    amb_cor = 0
    amb_tot = 0

    for (src, tgt), pred in zip(pairs, preds):
        n = min(len(src), len(tgt), len(pred))
        for i in range(n):
            sc = src[i]
            if sc in amb_set:
                tc, pc = tgt[i], pred[i]
                amb_tot += 1
                if tc == pc:
                    amb_cor += 1
                counts[sc][(tc, pc)] += 1

    # Compute per-slot F1 and per-char Macro-F1
    all_slot_f1s = []
    multi_char_f1s = []
    per_char_f1 = {}

    for sc, conf in counts.items():
        gold_labels = sorted(set(tc for (tc, _) in conf.keys()))
        char_f1s = []
        for g in gold_labels:
            tp = conf[(g, g)]
            fp = sum(v for (tc, pc), v in conf.items() if pc == g and tc != g)
            fn = sum(v for (tc, pc), v in conf.items() if tc == g and pc != g)
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            char_f1s.append(f1)
            all_slot_f1s.append(f1)
        mean_f1 = sum(char_f1s) / len(char_f1s)
        per_char_f1[sc] = (mean_f1, len(gold_labels), sum(conf.values()))
        if len(gold_labels) >= 2:
            multi_char_f1s.append(mean_f1)

    aca = 100.0 * amb_cor / max(1, amb_tot)
    macro_slot_f1 = 100.0 * sum(all_slot_f1s) / max(1, len(all_slot_f1s))
    multi_macro_f1 = 100.0 * sum(multi_char_f1s) / max(1, len(multi_char_f1s))
    return {
        "aca": aca,
        "macro_slot_f1": macro_slot_f1,
        "multi_macro_f1": multi_macro_f1,
        "num_multi": len(multi_char_f1s),
        "per_char_f1": per_char_f1,
    }


@torch.no_grad()
def predict_model(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id, window=4):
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
                for off in range(-window, window + 1):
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

    preds_idx = []
    for i in range(0, len(all_wins), 4096):
        w_t = torch.tensor(all_wins[i : i + 4096], dtype=torch.long, device=device)
        a_t = torch.tensor(all_ambs[i : i + 4096], dtype=torch.long, device=device)
        preds_idx.extend(model(w_t, a_t).argmax(dim=-1).cpu().tolist())

    converted = [[one_to_one.get(c, c) for c in src] for src, _ in pairs]
    for (s_idx, ci, sc), k in zip(positions, preds_idx):
        converted[s_idx][ci] = amb[sc][k]
    return ["".join(c) for c in converted]


def make_mixed_script(pairs: list[tuple[str, str]], seed: int = 42) -> list[tuple[str, str]]:
    """Randomly keep 50% of characters already in Traditional to test mixed-script robustness."""
    rng = random.Random(seed)
    mixed = []
    for src, tgt in pairs:
        chars = [tgt[i] if rng.random() < 0.5 else src[i] for i in range(len(src))]
        mixed.append(("".join(chars), tgt))
    return mixed


def main():
    tables = json.load(open(TABLES_PATH, "r", encoding="utf-8"))
    one_to_one = tables["one_to_one"]
    amb = tables["ambiguous"]
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}

    cand_offsets, cand_counts = [], []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        off += len(amb[c])

    emb_data = np.load(EMB_PATH, allow_pickle=True)
    char2id = {c: i for i, c in enumerate(list(emb_data["chars"]))}
    init_emb = svd_compress(emb_data["embeddings"], 48)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    s2hk = opencc.OpenCC("s2hk")

    # Load checkpoints
    models = {}
    for tag in ["exp1a_frozen_d48", "exp1b_unfrozen_d48", "exp1c_balanced_d48"]:
        p = CKPT_DIR / f"{tag}.pt"
        if p.exists():
            m = TinyDisambiguator(init_emb, cand_offsets, cand_counts, window=4, hidden_dim=128).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            models[tag] = m

    def load_jsonl(fname):
        with open(EVAL_DIR / fname, "r", encoding="utf-8") as f:
            return [(json.loads(l)["src"], json.loads(l)["tgt"]) for l in f]

    benchmarks = [
        ("Colloquial Cantonese (raptor_yue)", load_jsonl("raptor_yue_test.jsonl")),
        ("Cantonese Wiki (wiki_yue)", load_jsonl("wiki_yue_test.jsonl")),
        ("Balanced Full-Coverage (265 ch)", load_jsonl("full_coverage_s2hk_test.jsonl")),
        ("Mixed-Script Full-Coverage (50% Trad)", make_mixed_script(load_jsonl("full_coverage_s2hk_test.jsonl"))),
    ]

    for bname, pairs in benchmarks:
        print(f"\n============================================================")
        print(f"BENCHMARK: {bname} ({len(pairs)} sents)")
        print(f"============================================================")
        print(f"{'Model':24s} | {'ACA':>7s} | {'MacroSlotF1':>11s} | {'MultiSenseF1':>12s}")
        print("-" * 64)

        systems = [
            ("OpenCC (s2hk)", [s2hk.convert(s) for s, _ in pairs]),
            ("zhconv (zh-hk)", [zhconv.convert(s, "zh-hk") for s, _ in pairs]),
        ]
        for tag, m in models.items():
            systems.append((tag, predict_model(m, device, pairs, one_to_one, amb, amb_char_to_idx, char2id)))

        last_res = None
        for sname, preds in systems:
            res = compute_f1_metrics(pairs, preds, amb)
            print(f"{sname:24s} | {res['aca']:6.2f}% | {res['macro_slot_f1']:10.2f}% | {res['multi_macro_f1']:11.2f}% ({res['num_multi']} ch)")
            last_res = (sname, res)

        # Print per-char F1 for key Cantonese chars on Balanced Full-Coverage
        if bname.startswith("Balanced Full-Coverage"):
            print("\nKey Char Macro-F1 (OpenCC vs zhconv vs exp1c_balanced_d48):")
            res_map = {sname: compute_f1_metrics(pairs, preds, amb)["per_char_f1"] for sname, preds in systems}
            for ch in "系晒台着里只面干发后钟冲松准游划复历须借":
                o = res_map["OpenCC (s2hk)"].get(ch, (0, 0, 0))[0] * 100
                z = res_map["zhconv (zh-hk)"].get(ch, (0, 0, 0))[0] * 100
                e = res_map.get("exp1c_balanced_d48", {}).get(ch, (0, 0, 0))[0] * 100
                n_senses = res_map["OpenCC (s2hk)"].get(ch, (0, 0, 0))[1]
                print(f"  {ch} ({n_senses} senses): OpenCC={o:5.1f}% | zhconv={z:5.1f}% | exp1c={e:5.1f}%")


if __name__ == "__main__":
    main()
