#!/usr/bin/env python3
"""
Experiment 1 (Hill-Climb Step 1):
Ultra-lightweight Short-Window MLP on Turtle Keyboard's model.cng embeddings (PyTorch MPS).

Architecture (strictly local short context, NO sentence pool, NO transformer):
  1. 1:1 deterministic pre-pass on input string
  2. For each ambiguous char position i, look up ±W neighbor embeddings (W=4 -> 8 neighbors)
     from SVD-compressed model.cng embeddings (d=48)
  3. Hidden layer: Linear(2*W*d -> H=128) + ReLU
  4. Candidate-indexed output head: only dot-product the 2..5 candidate rows for amb_id[i]
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_data import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    WINDOW,
    tokenize_with_1to1_prepass,
)


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_tables.json"
EMB_PATH = ROOT / "data" / "cng_char_embeds.npz"
TRAIN_PATH = ROOT / "data" / "train_s2hk.npz"
VAL_PATH = ROOT / "data" / "val_s2hk.npz"
EVAL_DIR = ROOT / "eval"
CKPT_DIR = ROOT / "checkpoints"


class TinyDisambiguator(nn.Module):
    def __init__(
        self,
        init_embeds: np.ndarray,
        cand_offsets: list[int],
        cand_counts: list[int],
        window: int = 4,
        hidden_dim: int = 128,
        freeze_embed: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window = window
        self.embed_dim = init_embeds.shape[1]
        self.total_slots = sum(cand_counts)
        self.max_arity = max(cand_counts)

        self.embed = nn.Embedding.from_pretrained(
            torch.from_numpy(init_embeds), freeze=freeze_embed, padding_idx=PAD_ID
        )
        in_dim = (2 * window) * self.embed_dim
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

        # Flat candidate-indexed output table: [total_slots, hidden_dim]
        self.out_weight = nn.Parameter(torch.empty(self.total_slots, hidden_dim))
        self.out_bias = nn.Parameter(torch.zeros(self.total_slots))
        nn.init.xavier_uniform_(self.out_weight)

        # Precompute [num_amb, max_arity] index & mask tables for fast batched training on MPS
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
        # win_ids: [B, 2*W]
        e = self.embed(win_ids)                           # [B, 2*W, d]
        x = e.reshape(e.size(0), -1)                      # [B, 2*W*d]
        h = self.drop(F.relu(self.fc1(x)))                # [B, H]

        # Gather only the candidate rows for each sample's ambiguous char
        sidx = self.slot_idx[amb_ids]                     # [B, max_arity]
        smask = self.slot_mask[amb_ids]                   # [B, max_arity]
        w = self.out_weight[sidx]                         # [B, max_arity, H]
        b = self.out_bias[sidx]                           # [B, max_arity]

        logits = torch.einsum("bh,bkh->bk", h, w) + b     # [B, max_arity]
        logits = logits.masked_fill(~smask, -1e9)
        return logits


def svd_compress(emb: np.ndarray, out_dim: int) -> np.ndarray:
    if out_dim >= emb.shape[1]:
        return emb.astype(np.float32)
    # Center non-zero rows and compute top-k SVD
    mean = emb[6:].mean(axis=0, keepdims=True)
    centered = emb - mean
    _, _, vt = np.linalg.svd(centered[6:], full_matrices=False)
    proj = (centered @ vt[:out_dim].T).astype(np.float32)
    proj[PAD_ID] = 0.0
    return proj


@torch.no_grad()
def evaluate_file(
    model: TinyDisambiguator,
    device: torch.device,
    name: str,
    pairs: list[tuple[str, str]],
    one_to_one: dict[str, str],
    amb: dict[str, list[str]],
    amb_chars: list[str],
    amb_char_to_idx: dict[str, int],
    char2id: dict[str, int],
    window: int,
):
    model.eval()
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    amb_set = set(amb.keys())

    # Batch all ambiguous positions across the dataset for fast evaluation
    all_wins = []
    all_ambs = []
    sent_positions = []  # (sent_idx, char_idx, src_char)

    for s_idx, (src, tgt) in enumerate(pairs):
        tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, one_to_one, amb_default, char2id)
        L = len(tok_ids)
        for char_i, sc in enumerate(src):
            if sc in amb_set:
                ti = char_to_tok[char_i]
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
                sent_positions.append((s_idx, char_i, sc))

    # Run model in chunks
    preds_idx = []
    B = 4096
    for i in range(0, len(all_wins), B):
        w_t = torch.tensor(all_wins[i : i + B], dtype=torch.long, device=device)
        a_t = torch.tensor(all_ambs[i : i + B], dtype=torch.long, device=device)
        logits = model(w_t, a_t)
        preds_idx.extend(logits.argmax(dim=-1).cpu().tolist())

    # Reconstruct converted strings
    converted = [
        [one_to_one.get(c, c) for c in src] for src, _ in pairs
    ]
    for (s_idx, char_i, sc), cand_k in zip(sent_positions, preds_idx):
        converted[s_idx][char_i] = amb[sc][cand_k]

    # Compute exact same metrics as Experiment 0
    total_chars = 0
    correct_chars = 0
    amb_total = 0
    amb_correct = 0
    amb_sent_total = 0
    amb_sent_exact = 0
    char_stats = defaultdict(lambda: [0, 0])
    slot_stats = defaultdict(lambda: [0, 0])
    err_examples = defaultdict(Counter)

    for (src, tgt), pred_chars in zip(pairs, converted):
        pred = "".join(pred_chars)
        sent_has_amb = False
        sent_ok = True
        for sc, tc, pc in zip(src, tgt, pred):
            total_chars += 1
            if pc == tc:
                correct_chars += 1
            if sc in amb_set:
                sent_has_amb = True
                amb_total += 1
                char_stats[sc][1] += 1
                slot_stats[(sc, tc)][1] += 1
                if pc == tc:
                    amb_correct += 1
                    char_stats[sc][0] += 1
                    slot_stats[(sc, tc)][0] += 1
                else:
                    sent_ok = False
                    err_examples[sc][(tc, pc)] += 1
        if sent_has_amb:
            amb_sent_total += 1
            if sent_ok:
                amb_sent_exact += 1

    slot_accs = [c / t for (c, t) in slot_stats.values() if t > 0]
    macro_slot = sum(slot_accs) / max(1, len(slot_accs))
    char_accs = [c / t for (c, t) in char_stats.values() if t > 0]
    macro_char = sum(char_accs) / max(1, len(char_accs))

    print(f"\n=== {name} ===")
    print(f"  Overall Char Acc         : {correct_chars}/{total_chars} ({100*correct_chars/max(1,total_chars):.3f}%)")
    print(f"  Ambiguous Char Acc (ACA) : {amb_correct}/{amb_total} ({100*amb_correct/max(1,amb_total):.3f}%)")
    print(f"  Macro Char Acc ({len(char_accs)} ch) : {100*macro_char:.2f}%")
    print(f"  Macro Slot Acc ({len(slot_accs)} sl) : {100*macro_slot:.2f}%")
    print(f"  Ambiguous Sent Exact     : {amb_sent_exact}/{amb_sent_total} ({100*amb_sent_exact/max(1,amb_sent_total):.2f}%)")

    err_ranked = sorted(
        [(tot - cor, sc, cor, tot) for sc, (cor, tot) in char_stats.items() if tot > cor],
        reverse=True,
    )
    print("  Top 8 Error Chars:")
    for errs, sc, cor, tot in err_ranked[:8]:
        top_conf = err_examples[sc].most_common(2)
        conf_str = ", ".join(f"{t}->{p}:{n}" for (t, p), n in top_conf)
        print(f"    {sc}: {cor}/{tot} ({100*cor/tot:.1f}%) | errs={errs} [{conf_str}]")

    return 100 * amb_correct / max(1, amb_total), 100 * macro_slot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-dim", type=int, default=48)
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--window", type=int, default=4)
    ap.add_argument("--freeze-embed", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--embed-lr", type=float, default=None)
    ap.add_argument("--balance-alpha", type=float, default=0.0, help="Inverse-freq weighting exponent per amb char (e.g. 0.25)")
    ap.add_argument("--tag", type=str, default="exp1")
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device} | tag={args.tag} | d={args.embed_dim} H={args.hidden_dim} W=±{args.window} freeze={args.freeze_embed}")

    tables = json.load(open(TABLES_PATH, "r", encoding="utf-8"))
    one_to_one = tables["one_to_one"]
    amb = tables["ambiguous"]
    amb_chars = sorted(amb.keys())
    amb_char_to_idx = {c: i for i, c in enumerate(amb_chars)}

    cand_offsets = []
    cand_counts = []
    off = 0
    for c in amb_chars:
        cand_offsets.append(off)
        cand_counts.append(len(amb[c]))
        off += len(amb[c])

    emb_data = np.load(EMB_PATH, allow_pickle=True)
    chars = list(emb_data["chars"])
    char2id = {c: i for i, c in enumerate(chars)}
    raw_emb = emb_data["embeddings"]
    init_emb = svd_compress(raw_emb, args.embed_dim)

    # Load prepared train/val arrays
    tr = np.load(TRAIN_PATH)
    va = np.load(VAL_PATH)

    # Slice window if args.window < WINDOW (4)
    def slice_win(w_arr: np.ndarray, w: int) -> np.ndarray:
        if w == WINDOW:
            return w_arr
        # w_arr has [left_4, left_3, left_2, left_1, right_1, right_2, right_3, right_4]
        left = w_arr[:, WINDOW - w : WINDOW]
        right = w_arr[:, WINDOW : WINDOW + w]
        return np.concatenate([left, right], axis=1)

    tr_w = torch.from_numpy(slice_win(tr["windows"], args.window).astype(np.int64))
    tr_a = torch.from_numpy(tr["amb_ids"].astype(np.int64))
    tr_y = torch.from_numpy(tr["labels"].astype(np.int64))

    va_w = torch.from_numpy(slice_win(va["windows"], args.window).astype(np.int64))
    va_a = torch.from_numpy(va["amb_ids"].astype(np.int64))
    va_y = torch.from_numpy(va["labels"].astype(np.int64))

    print(f"Train examples: {len(tr_y):,} | Val examples: {len(va_y):,}")

    model = TinyDisambiguator(
        init_embeds=init_emb,
        cand_offsets=cand_offsets,
        cand_counts=cand_counts,
        window=args.window,
        hidden_dim=args.hidden_dim,
        freeze_embed=args.freeze_embed,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,} (trainable={train_params:,}) | Est INT8 size: {total_params/1024:.1f} KB")

    if args.embed_lr is not None and not args.freeze_embed:
        param_groups = [
            {"params": [model.embed.weight], "lr": args.embed_lr, "weight_decay": 1e-4},
            {"params": [p for n, p in model.named_parameters() if n != "embed.weight" and p.requires_grad], "lr": args.lr, "weight_decay": 1e-3},
        ]
    else:
        param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 1e-4}]

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Optional per-slot inverse-frequency sample weights for minority-sense disambiguation
    sample_weights = None
    if args.balance_alpha > 0.0:
        slot_counts = np.zeros(model.total_slots, dtype=np.float64)
        amb_totals = np.zeros(len(amb_chars), dtype=np.float64)
        a_np = tr["amb_ids"]
        y_np = tr["labels"]
        offs_np = np.array(cand_offsets, dtype=np.int64)
        flat_slots = offs_np[a_np] + y_np
        np.add.at(slot_counts, flat_slots, 1.0)
        np.add.at(amb_totals, a_np, 1.0)
        slot_w = np.ones(model.total_slots, dtype=np.float32)
        for a_idx, (off, cnt) in enumerate(zip(cand_offsets, cand_counts)):
            tot = amb_totals[a_idx]
            if tot > 0:
                for k in range(cnt):
                    c = slot_counts[off + k]
                    if c > 0:
                        p = c / tot
                        slot_w[off + k] = min(6.0, float((1.0 / p) ** args.balance_alpha))
        # Normalize so mean weight ~ 1.0
        sw = slot_w[flat_slots]
        sw = sw / sw.mean()
        sample_weights = torch.from_numpy(sw.astype(np.float32))
        print(f"Enabled minority-sense weighting alpha={args.balance_alpha} (min={sw.min():.2f}, max={sw.max():.2f})")

    N = len(tr_y)
    B = args.batch_size
    best_val = 0.0
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{args.tag}.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(N)
        t0 = time.perf_counter()
        loss_sum = 0.0
        steps = 0
        for i in range(0, N, B):
            idx = perm[i : i + B]
            wb = tr_w[idx].to(device)
            ab = tr_a[idx].to(device)
            yb = tr_y[idx].to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(wb, ab)
            if sample_weights is not None:
                swb = sample_weights[idx].to(device)
                loss = (F.cross_entropy(logits, yb, reduction="none") * swb).mean()
            else:
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()

            loss_sum += loss.item()
            steps += 1
        sched.step()

        # Val accuracy + Val Multi-Sense Macro-F1 (so we don't just optimize majority class!)
        model.eval()
        val_cor = 0
        val_conf = defaultdict(Counter)
        with torch.no_grad():
            for i in range(0, len(va_y), 4096):
                wb = va_w[i : i + 4096].to(device)
                ab = va_a[i : i + 4096].to(device)
                yb = va_y[i : i + 4096].to(device)
                preds = model(wb, ab).argmax(dim=-1)
                val_cor += (preds == yb).sum().item()
                for a_i, y_i, p_i in zip(ab.cpu().tolist(), yb.cpu().tolist(), preds.cpu().tolist()):
                    val_conf[a_i][(y_i, p_i)] += 1
        val_acc = 100.0 * val_cor / len(va_y)
        multi_f1s = []
        for a_i, conf in val_conf.items():
            golds = set(y_i for (y_i, _) in conf.keys())
            if len(golds) >= 2:
                f1s = []
                for g in golds:
                    tp = conf[(g, g)]
                    fp = sum(v for (y_i, p_i), v in conf.items() if p_i == g and y_i != g)
                    fn = sum(v for (y_i, p_i), v in conf.items() if y_i == g and p_i != g)
                    f1s.append((2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
                multi_f1s.append(sum(f1s) / len(f1s))
        val_f1 = 100.0 * sum(multi_f1s) / max(1, len(multi_f1s))
        dt = time.perf_counter() - t0
        mark = "*" if val_f1 > best_val else ""
        if val_f1 > best_val:
            best_val = val_f1
            torch.save(model.state_dict(), ckpt_path)
        print(f"Epoch {ep:2d}/{args.epochs} | loss={loss_sum/steps:.4f} | val_ACA={val_acc:.2f}% | val_MultiF1={val_f1:.2f}% | {dt:.1f}s {mark}")

    # Load best checkpoint and run full test benchmarks
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    for label, fname in [
        ("BENCHMARK A: Colloquial Cantonese (raptor_yue_test)", "raptor_yue_test.jsonl"),
        ("BENCHMARK B: Cantonese Wiki (wiki_yue_test)", "wiki_yue_test.jsonl"),
        ("BENCHMARK C: Balanced Full-Coverage (full_coverage_s2hk_test)", "full_coverage_s2hk_test.jsonl"),
    ]:
        pairs = []
        with open(EVAL_DIR / fname, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pairs.append((r["src"], r["tgt"]))
        evaluate_file(model, device, label, pairs, one_to_one, amb, amb_chars, amb_char_to_idx, char2id, args.window)

    # Cantonese A-not-A sanity check
    print("\n=== Cantonese A-not-A Check ===")
    anota = [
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
    ]
    model.eval()
    amb_default = {sc: cands[0] for sc, cands in amb.items()}
    with torch.no_grad():
        for src, tgt in anota:
            tok_ids, char_to_tok = tokenize_with_1to1_prepass(src, one_to_one, amb_default, char2id)
            L = len(tok_ids)
            out = [one_to_one.get(c, c) for c in src]
            for ci, sc in enumerate(src):
                if sc in amb:
                    ti = char_to_tok[ci]
                    win = []
                    for off in range(-args.window, args.window + 1):
                        if off == 0:
                            continue
                        pos = ti + off
                        if pos < 0:
                            win.append(BOS_ID if pos == -1 else PAD_ID)
                        elif pos >= L:
                            win.append(EOS_ID if pos == L else PAD_ID)
                        else:
                            win.append(tok_ids[pos])
                    w_t = torch.tensor([win], dtype=torch.long, device=device)
                    a_t = torch.tensor([amb_char_to_idx[sc]], dtype=torch.long, device=device)
                    k = model(w_t, a_t).argmax(dim=-1).item()
                    out[ci] = amb[sc][k]
            pred = "".join(out)
            ok = "✅" if pred == tgt else f"❌ (expected {tgt})"
            print(f"  {src:24s} -> {pred:24s} {ok}")


if __name__ == "__main__":
    main()
