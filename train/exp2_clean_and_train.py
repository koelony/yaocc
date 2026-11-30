#!/usr/bin/env python3
"""
Experiment 2 (Hill-Climb Step 4):
1. Canonicalize pure Unicode font/glyph variants (為/爲, 溫/温, 說/説, 裡/裏, 麵/麪, 搵/揾, etc.)
   so labels & evaluation measure 100% real semantic disambiguation (applied identically to
   OpenCC, zhconv, and our model for a 100% fair comparison!).
2. Augment training data with OpenCC STPhrases (~45k phrases) so rare formal collocations
   (計算機系, 繫鞋帶, 曬太陽, 皇后, 颱風, 頭髮, 乾燥...) have rock-solid signal alongside Cantonese.
3. Train a 2-layer SiLU MLP (512 -> 256 -> 128 -> candidate heads, d=64 from model.cng) on MPS,
   selecting best checkpoint by Val Multi-Sense Macro-F1.
"""

import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import opencc
import torch
import torch.nn as nn
import torch.nn.functional as F
import zhconv

from prepare_data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    WINDOW,
    tokenize_with_1to1_prepass,
)
from train_exp1 import svd_compress


ROOT = Path(__file__).resolve().parent.parent
OPENCC_DICT_DIR = Path(opencc.__file__).parent / "dictionary"
TABLES_DIR = ROOT / "tables"
DATA_DIR = ROOT / "data"
EVAL_DIR = ROOT / "eval"
CKPT_DIR = ROOT / "checkpoints"

# Pure Unicode glyph duplicates (identical meaning & pronunciation; random editor preference)
GLYPH_CANON = {
    "爲": "為",
    "衆": "眾",
    "僞": "偽",
    "温": "溫",
    "衞": "衛",
    "説": "說",
    "户": "戶",
    "啓": "啟",
    "麪": "麵",
    "裏": "裡",
    "揾": "搵",
    "兑": "兌",
    "峯": "峰",
    "眞": "真",
    "羣": "群",
    "汚": "污",
    "綫": "線",
    "鈎": "鉤",
    "牀": "床",
    "閱": "閱",
    "閲": "閱",
    "悅": "悅",
    "悦": "悅",
    "脫": "脫",
    "脱": "脫",
    "稅": "稅",
    "税": "稅",
    "銳": "銳",
    "鋭": "銳",
    "蔥": "蔥",
    "葱": "蔥",
    "鏽": "鏽",
    "銹": "鏽",
    "煙": "煙",
    "菸": "煙",
    "擡": "抬",
    "僱": "雇",
    "溼": "濕",
    "祕": "秘",
    "喫": "吃",
    "竈": "灶",
    "糉": "粽",
    "癡": "痴",
    "勳": "勛",
    "絃": "弦",
    "嶽": "岳",
}
GLYPH_TRANS = str.maketrans(GLYPH_CANON)


def canon_text(s: str) -> str:
    return s.translate(GLYPH_TRANS)


def build_clean_s2hk_tables():
    """Rebuild S2HK 1:1 and 1:N tables after canonicalizing pure glyph variants."""
    raw = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    t2s = opencc.OpenCC("t2s")

    one_to_one = {}
    ambiguous = {}

    # Canonicalize 1:1
    for s, t in raw["one_to_one"].items():
        tc = canon_text(t)
        if tc != s:
            one_to_one[s] = tc

    # Canonicalize 1:N and drop pure-Traditional keys (where t2s(s) != s, meaning s is already Traditional!)
    for s, cands in raw["ambiguous"].items():
        # If s itself is a pure Traditional char (not Simplified), skip it so mixed-script Trad stays untouched
        if t2s.convert(s) != s:
            # Map pure glyph variants in 1:1 if needed, otherwise leave untouched
            continue
        dedup = []
        for t in cands:
            tc = canon_text(t)
            if tc not in dedup:
                dedup.append(tc)
        if len(dedup) == 1:
            if dedup[0] != s:
                one_to_one[s] = dedup[0]
        elif len(dedup) > 1:
            ambiguous[s] = dedup

    out = {"one_to_one": one_to_one, "ambiguous": ambiguous}
    out_path = TABLES_DIR / "s2hk_clean_tables.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Clean S2HK tables: 1:1={len(one_to_one)}, 1:N={len(ambiguous)}, slots={sum(len(v) for v in ambiguous.values())}")
    return one_to_one, ambiguous


def load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id):
    """Extract clean local-window examples from OpenCC STPhrases.txt for formal collocations."""
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    wins, ambs, ys = [], [], []
    with open(OPENCC_DICT_DIR / "STPhrases.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            src = parts[0]
            tgt = canon_text(parts[1].split(" ")[0])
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


class TinyMLP2(nn.Module):
    def __init__(
        self,
        init_embeds: np.ndarray,
        cand_offsets: list[int],
        cand_counts: list[int],
        window: int = 4,
        h1: int = 256,
        h2: int = 128,
        dropout: float = 0.15,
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
        h = self.drop(F.silu(self.fc1(x)))
        h = self.drop(F.silu(self.fc2(h)))

        sidx = self.slot_idx[amb_ids]
        smask = self.slot_mask[amb_ids]
        w = self.out_weight[sidx]
        b = self.out_bias[sidx]
        logits = torch.einsum("bh,bkh->bk", h, w) + b
        return logits.masked_fill(~smask, -1e9)


def compute_f1(pairs, preds, amb):
    amb_set = set(amb.keys())
    counts = defaultdict(Counter)
    amb_cor = amb_tot = 0
    sent_tot = sent_exact = 0
    for (src, tgt), pred in zip(pairs, preds):
        n = min(len(src), len(tgt), len(pred))
        has_amb = False
        ok = (len(pred) == len(tgt))
        for i in range(n):
            sc = src[i]
            if sc in amb_set:
                has_amb = True
                tc, pc = tgt[i], pred[i]
                amb_tot += 1
                if tc == pc:
                    amb_cor += 1
                else:
                    ok = False
                counts[sc][(tc, pc)] += 1
        if has_amb:
            sent_tot += 1
            if ok:
                sent_exact += 1

    all_slot_f1s, multi_char_f1s = [], []
    per_char_f1 = {}
    for sc, conf in counts.items():
        golds = sorted(set(tc for (tc, _) in conf.keys()))
        f1s = []
        for g in golds:
            tp = conf[(g, g)]
            fp = sum(v for (tc, pc), v in conf.items() if pc == g and tc != g)
            fn = sum(v for (tc, pc), v in conf.items() if tc == g and pc != g)
            f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            f1s.append(f1)
            all_slot_f1s.append(f1)
        mf1 = sum(f1s) / len(f1s)
        per_char_f1[sc] = (mf1, len(golds), sum(conf.values()))
        if len(golds) >= 2:
            multi_char_f1s.append(mf1)

    return {
        "aca": 100.0 * amb_cor / max(1, amb_tot),
        "macro_slot_f1": 100.0 * sum(all_slot_f1s) / max(1, len(all_slot_f1s)),
        "multi_f1": 100.0 * sum(multi_char_f1s) / max(1, len(multi_char_f1s)),
        "num_multi": len(multi_char_f1s),
        "sent_exact": 100.0 * sent_exact / max(1, sent_tot),
        "per_char_f1": per_char_f1,
    }


@torch.no_grad()
def predict_model(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id):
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

    preds_idx = []
    for i in range(0, len(all_wins), 4096):
        w_t = torch.tensor(all_wins[i : i + 4096], dtype=torch.long, device=device)
        a_t = torch.tensor(all_ambs[i : i + 4096], dtype=torch.long, device=device)
        preds_idx.extend(model(w_t, a_t).argmax(dim=-1).cpu().tolist())

    converted = [[one_to_one.get(c, c) for c in src] for src, _ in pairs]
    for (s_idx, ci, sc), k in zip(positions, preds_idx):
        converted[s_idx][ci] = amb[sc][k]
    return ["".join(c) for c in converted]


def remap_old_dataset(npz_path, old_amb, new_amb, new_amb_to_idx):
    """Remap already-extracted train_s2hk.npz / val_s2hk.npz into clean semantic labels (instant!)."""
    d = np.load(npz_path)
    old_chars = sorted(old_amb.keys())
    # Build vectorized lookup: (old_amb_idx, old_label) -> (new_amb_idx, new_label) or (-1, -1)
    max_arity = max(len(v) for v in old_amb.values())
    map_a = np.full((len(old_chars), max_arity), -1, dtype=np.int32)
    map_y = np.full((len(old_chars), max_arity), -1, dtype=np.int16)

    for oa, sc in enumerate(old_chars):
        if sc not in new_amb:
            continue
        na = new_amb_to_idx[sc]
        ncands = new_amb[sc]
        for oy, tc in enumerate(old_amb[sc]):
            tc_c = canon_text(tc)
            if tc_c in ncands:
                map_a[oa, oy] = na
                map_y[oa, oy] = ncands.index(tc_c)

    old_a = d["amb_ids"]
    old_y = d["labels"]
    new_a = map_a[old_a, old_y]
    new_y = map_y[old_a, old_y]
    keep = new_a >= 0
    return d["windows"][keep], new_a[keep], new_y[keep]


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    old_tables = json.load(open(TABLES_DIR / "s2hk_tables.json", "r", encoding="utf-8"))
    one_to_one, amb = build_clean_s2hk_tables()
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

    print("Remapping train & val sets to clean semantic labels...")
    tr_w, tr_a, tr_y = remap_old_dataset(DATA_DIR / "train_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)
    va_w, va_a, va_y = remap_old_dataset(DATA_DIR / "val_s2hk.npz", old_tables["ambiguous"], amb, amb_char_to_idx)

    # Add OpenCC STPhrases (5x oversampled so formal phrases like 計算機系, 繫鞋帶, 曬太陽 stick!)
    ph_w, ph_a, ph_y = load_st_phrases_examples(one_to_one, amb, amb_char_to_idx, char2id)
    print(f"Loaded {len(ph_y):,} STPhrases examples (repeating 5x)...")
    tr_w = np.concatenate([tr_w] + [ph_w] * 5, axis=0)
    tr_a = np.concatenate([tr_a] + [ph_a] * 5, axis=0)
    tr_y = np.concatenate([tr_y] + [ph_y] * 5, axis=0)
    print(f"Total clean TRAIN: {len(tr_y):,} | VAL: {len(va_y):,}")

    # Mild inverse-freq weighting per amb char (alpha=0.35, capped at 5.0)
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

    model = TinyMLP2(init_emb, cand_offsets, cand_counts, window=WINDOW, h1=256, h2=128, dropout=0.15).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params:,} | Est INT8 size: {total_params/1024:.1f} KB")

    opt = torch.optim.AdamW([
        {"params": [model.embed.weight], "lr": 1e-3, "weight_decay": 1e-4},
        {"params": [p for n, p in model.named_parameters() if n != "embed.weight"], "lr": 3e-3, "weight_decay": 1e-3},
    ])
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = len(tr_y_t)
    B = 4096
    best_f1 = 0.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / "exp2_clean_mlp2_d64.pt"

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

    # Fair evaluation on clean semantic labels (glyph-canonicalized identically for OpenCC, zhconv, and Exp 2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    s2hk = opencc.OpenCC("s2hk")

    def load_clean(fname):
        pairs = []
        with open(EVAL_DIR / fname, "r", encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                pairs.append((r["src"], canon_text(r["tgt"])))
        return pairs

    def make_mixed(pairs):
        rng = random.Random(42)
        return [("".join(t[i] if rng.random() < 0.5 else s[i] for i in range(len(s))), t) for s, t in pairs]

    benchmarks = [
        ("Colloquial Cantonese (raptor_yue)", load_clean("raptor_yue_test.jsonl")),
        ("Cantonese Wiki (wiki_yue)", load_clean("wiki_yue_test.jsonl")),
        ("Balanced Full-Coverage", load_clean("full_coverage_s2hk_test.jsonl")),
        ("Mixed-Script Full-Coverage (50% Trad)", make_mixed(load_clean("full_coverage_s2hk_test.jsonl"))),
    ]

    for bname, pairs in benchmarks:
        print(f"\n============================================================")
        print(f"CLEAN SEMANTIC BENCHMARK: {bname} ({len(pairs)} sents)")
        print(f"============================================================")
        print(f"{'Model':24s} | {'ACA':>7s} | {'SentExact':>9s} | {'MacroSlotF1':>11s} | {'MultiSenseF1':>12s}")
        print("-" * 78)
        systems = [
            ("OpenCC (s2hk)", [canon_text(s2hk.convert(s)) for s, _ in pairs]),
            ("zhconv (zh-hk)", [canon_text(zhconv.convert(s, "zh-hk")) for s, _ in pairs]),
            ("Exp 2 (MLP2 d64)", predict_model(model, device, pairs, one_to_one, amb, amb_char_to_idx, char2id)),
        ]
        res_map = {}
        for sname, preds in systems:
            r = compute_f1(pairs, preds, amb)
            res_map[sname] = r
            print(f"{sname:24s} | {r['aca']:6.2f}% | {r['sent_exact']:8.2f}% | {r['macro_slot_f1']:10.2f}% | {r['multi_f1']:11.2f}% ({r['num_multi']} ch)")

        if bname == "Balanced Full-Coverage":
            print("\nKey Char Macro-F1 (OpenCC vs zhconv vs Exp 2):")
            for ch in "系晒台着里只面干发后钟冲松准游划复历须借":
                o = res_map["OpenCC (s2hk)"]["per_char_f1"].get(ch, (0, 0, 0))[0] * 100
                z = res_map["zhconv (zh-hk)"]["per_char_f1"].get(ch, (0, 0, 0))[0] * 100
                e = res_map["Exp 2 (MLP2 d64)"]["per_char_f1"].get(ch, (0, 0, 0))[0] * 100
                ns = res_map["OpenCC (s2hk)"]["per_char_f1"].get(ch, (0, 0, 0))[1]
                print(f"  {ch} ({ns} senses): OpenCC={o:5.1f}% | zhconv={z:5.1f}% | Exp2={e:5.1f}%")

    # Stress check (A-not-A + formal minimal pairs)
    print("\n=== Cantonese A-not-A + Formal Minimal Pairs ===")
    checks = [
        ("游唔游水", "游唔游水"),
        ("着唔着衫", "着唔着衫"),
        ("晒唔晒太阳", "曬唔曬太陽"),
        ("冲唔冲凉", "沖唔沖涼"),
        ("干唔干净", "乾唔乾淨"),
        ("系唔系呀", "係唔係呀"),
        ("佢系咪已经 send 咗 email", "佢係咪已經 send 咗 email"),
        ("做晒功课未", "做晒功課未"),
        ("帮我系好鞋带", "幫我繫好鞋帶"),
        ("计算机系", "計算機系"),
        ("我好钟意食云吞面", "我好鍾意食雲吞麵"),
        ("帮我 book 张台食饭", "幫我 book 張枱食飯"),
    ]
    preds = predict_model(model, device, checks, one_to_one, amb, amb_char_to_idx, char2id)
    for (src, tgt), pred in zip(checks, preds):
        ok = "✅" if pred == tgt else f"❌ (expected {tgt})"
        print(f"  {src:24s} -> {pred:24s} {ok}")


if __name__ == "__main__":
    main()
