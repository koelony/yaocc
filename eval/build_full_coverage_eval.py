#!/usr/bin/env python3
"""
Build a Balanced Full-Coverage S2HK Eval Set covering as many of the 357 ambiguous
characters (and 743 candidate slots) as possible from real held-out Cantonese & HK text
(zero audio downloads):
  1. ming030890/wiki-yue-high-quality (10% deterministic hash `test` bucket)
  2. raptorkwok/cantonese-chinese-parallel-corpus-base (`test.json`, colloquial yue + formal zh)
Then benchmark OpenCC (s2hk) and zhconv (zh-hk) baselines.
"""

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import opencc
import zhconv
from datasets import load_dataset
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_tables.json"
EVAL_DIR = ROOT / "eval"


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
        if 6 <= len(s) <= 120:
            cjk = sum(1 for c in s if 0x4E00 <= ord(c) <= 0x9FFF)
            if cjk >= 4:
                out.append(s)
    return out


def eval_converter(name: str, fn, pairs: list[tuple[str, str]], amb_dict: dict[str, list[str]]):
    amb_set = set(amb_dict.keys())
    total_chars = 0
    correct_chars = 0
    amb_total = 0
    amb_correct = 0
    amb_sent_total = 0
    amb_sent_exact = 0
    char_stats = defaultdict(lambda: [0, 0])
    slot_stats = defaultdict(lambda: [0, 0])
    err_examples = defaultdict(Counter)

    t0 = time.perf_counter()
    for src, tgt in pairs:
        pred = fn(src)
        n = min(len(pred), len(tgt), len(src))
        sent_has_amb = False
        sent_ok = (len(pred) == len(tgt))
        for i in range(n):
            sc, tc, pc = src[i], tgt[i], pred[i]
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
    elapsed = time.perf_counter() - t0

    # Macro accuracy across all observed (src_char, target_cand) slots
    slot_accs = [c / t for (c, t) in slot_stats.values() if t > 0]
    macro_slot_acc = sum(slot_accs) / max(1, len(slot_accs))

    # Macro accuracy across all observed ambiguous chars
    char_accs = [c / t for (c, t) in char_stats.values() if t > 0]
    macro_char_acc = sum(char_accs) / max(1, len(char_accs))

    print(f"\n--- {name} ---")
    print(f"  Overall Char Acc         : {correct_chars}/{total_chars} ({100*correct_chars/max(1,total_chars):.3f}%)")
    print(f"  Ambiguous Char Acc (ACA) : {amb_correct}/{amb_total} ({100*amb_correct/max(1,amb_total):.3f}%)")
    print(f"  Macro Char Acc ({len(char_accs)} ch) : {100*macro_char_acc:.2f}%")
    print(f"  Macro Slot Acc ({len(slot_accs)} sl) : {100*macro_slot_acc:.2f}%")
    print(f"  Ambiguous Sent Exact     : {amb_sent_exact}/{amb_sent_total} ({100*amb_sent_exact/max(1,amb_sent_total):.2f}%)")
    print(f"  Speed (Python)           : {total_chars/elapsed:,.0f} chars/sec ({elapsed*1000:.1f} ms)")

    err_ranked = sorted(
        [(tot - cor, sc, cor, tot) for sc, (cor, tot) in char_stats.items() if tot > cor],
        reverse=True,
    )
    print("  Top 10 Error Chars:")
    for errs, sc, cor, tot in err_ranked[:10]:
        top_conf = err_examples[sc].most_common(2)
        conf_str = ", ".join(f"{t}->{p}:{n}" for (t, p), n in top_conf)
        print(f"    {sc}: {cor}/{tot} ({100*cor/tot:.1f}%) | errs={errs} [{conf_str}]")


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    tables = json.load(open(TABLES_PATH, "r", encoding="utf-8"))
    amb = tables["ambiguous"]
    amb_set = set(amb.keys())

    t2s = opencc.OpenCC("t2s")
    s2hk = opencc.OpenCC("s2hk")

    # Slot quota: collect up to K=5 sentences per (src_char, target_cand)
    K = 5
    slot_counts = Counter()
    balanced_sents: list[dict] = []
    seen_balanced = set()

    def try_add_balanced(src: str, tgt: str, source_name: str):
        if tgt in seen_balanced:
            return
        needed_slots = []
        for sc, tc in zip(src, tgt):
            if sc in amb_set:
                if tc not in amb[sc]:
                    return  # skip noisy/out-of-table char
                if slot_counts[(sc, tc)] < K:
                    needed_slots.append((sc, tc))
        if not needed_slots:
            return
        seen_balanced.add(tgt)
        for sl in set(needed_slots):
            slot_counts[sl] += 1
        balanced_sents.append({"src": src, "tgt": tgt, "source": source_name})

    # 1. Load raptorkwok/cantonese-chinese-parallel-corpus-base test.json (1.7 MB, pure text!)
    print("Downloading raptorkwok/cantonese-chinese-parallel-corpus-base test.json...")
    raptor_path = hf_hub_download(
        repo_id="raptorkwok/cantonese-chinese-parallel-corpus-base",
        filename="test.json",
        repo_type="dataset",
    )
    raptor_yue_pairs = []
    with open(raptor_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
        if raw.startswith("["):
            rows = json.loads(raw)
        else:
            rows = [json.loads(line) for line in raw.splitlines() if line.strip()]

    print(f"Loaded {len(rows)} rows from raptor test.json (keys: {list(rows[0].keys()) if rows else []})")
    for row in rows:
        # Check field names dynamically
        yue_text = row.get("yue") or row.get("cantonese") or row.get("translation", {}).get("yue", "")
        zh_text = row.get("zh") or row.get("mandarin") or row.get("translation", {}).get("zh", "")
        for text, tag in [(yue_text, "raptor_yue"), (zh_text, "raptor_zh")]:
            if not text or not isinstance(text, str):
                continue
            for sent in split_sentences(text):
                simp = t2s.convert(sent)
                if len(simp) != len(sent):
                    continue
                if tag == "raptor_yue" and len(raptor_yue_pairs) < 2000:
                    # Validate
                    ok = True
                    has_amb = False
                    for sc, tc in zip(simp, sent):
                        if sc in amb_set:
                            has_amb = True
                            if tc not in amb[sc]:
                                ok = False
                                break
                    if ok and has_amb:
                        raptor_yue_pairs.append((simp, sent))
                try_add_balanced(simp, sent, tag)

    # Save colloquial Cantonese test set
    raptor_out = EVAL_DIR / "raptor_yue_test.jsonl"
    with open(raptor_out, "w", encoding="utf-8") as f:
        for src, tgt in raptor_yue_pairs:
            f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
    print(f"Saved {len(raptor_yue_pairs)} colloquial Cantonese test sents -> {raptor_out}")

    # 2. Scan full test bucket (10%) of ming030890/wiki-yue-high-quality (56 MB parquet, pure text!)
    print("Loading ming030890/wiki-yue-high-quality (pure text parquet)...")
    ds = load_dataset("ming030890/wiki-yue-high-quality", split="train")
    print(f"Scanning test bucket across {len(ds)} articles for rare ambiguous char coverage...")
    for row in ds:
        for sent in split_sentences(row["text"]):
            if split_bucket(sent) != "test":
                continue
            simp = t2s.convert(sent)
            if len(simp) != len(sent):
                continue
            try_add_balanced(simp, sent, "wiki_yue")

    # Save balanced full-coverage test set
    bal_out = EVAL_DIR / "full_coverage_s2hk_test.jsonl"
    with open(bal_out, "w", encoding="utf-8") as f:
        for item in balanced_sents:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Coverage report
    covered_chars = set(sc for (sc, _) in slot_counts.keys())
    char_to_senses = defaultdict(set)
    for sc, tc in slot_counts.keys():
        char_to_senses[sc].add(tc)
    multi_sense_chars = [sc for sc, ts in char_to_senses.items() if len(ts) >= 2]
    uncovered_chars = sorted(amb_set - covered_chars)

    print("\n==========================================")
    print("FULL-COVERAGE EVAL SET SUMMARY")
    print("==========================================")
    print(f"  Total balanced sentences : {len(balanced_sents)}")
    print(f"  Ambiguous chars covered  : {len(covered_chars)} / {len(amb)} ({100*len(covered_chars)/len(amb):.1f}%)")
    print(f"  Chars with >=2 senses    : {len(multi_sense_chars)} / {len(amb)}")
    print(f"  Candidate slots covered  : {len(slot_counts)} / {sum(len(v) for v in amb.values())}")
    print(f"  Uncovered rare chars ({len(uncovered_chars)}): {''.join(uncovered_chars[:50])}{'...' if len(uncovered_chars)>50 else ''}")

    bal_pairs = [(x["src"], x["tgt"]) for x in balanced_sents]

    print("\n==========================================")
    print(f"BENCHMARK A: Colloquial Cantonese Test ({len(raptor_yue_pairs)} sents)")
    print("==========================================")
    eval_converter("OpenCC (s2hk)", s2hk.convert, raptor_yue_pairs, amb)
    eval_converter("zhconv (zh-hk)", lambda s: zhconv.convert(s, "zh-hk"), raptor_yue_pairs, amb)

    print("\n==========================================")
    print(f"BENCHMARK B: Balanced Full-Coverage Test ({len(bal_pairs)} sents)")
    print("==========================================")
    eval_converter("OpenCC (s2hk)", s2hk.convert, bal_pairs, amb)
    eval_converter("zhconv (zh-hk)", lambda s: zhconv.convert(s, "zh-hk"), bal_pairs, amb)


if __name__ == "__main__":
    main()
