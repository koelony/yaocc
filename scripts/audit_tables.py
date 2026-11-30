#!/usr/bin/env python3
"""
Experiment 0: Audit OpenCC & zhconv character conversion tables.
Extracts deterministic 1:1 mappings vs 1:N ambiguous characters for S2HK, S2TW, and T2S.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import opencc
import zhconv


OPENCC_DICT_DIR = Path(opencc.__file__).parent / "dictionary"
ZHCONV_DICT_PATH = Path(zhconv.__file__).parent / "zhcdict.json"
OUT_DIR = Path(__file__).resolve().parent.parent / "tables"


def load_opencc_dict(filename: str) -> dict[str, list[str]]:
    mapping: dict[str, list[str]] = {}
    path = OPENCC_DICT_DIR / filename
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                continue
            src, dsts = parts
            mapping[src] = dsts.split(" ")
    return mapping


def compose_s2_variant(
    st_chars: dict[str, list[str]],
    variant_chars: dict[str, list[str]],
    st_phrases: dict[str, list[str]],
    zhconv_map: dict[str, str],
    cantonese_extra: dict[str, list[str]] | None = None,
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """
    Build complete candidate sets for single Simplified -> Traditional (HK or TW) chars.
    Combines:
      1. OpenCC STCharacters composed with HKVariants/TWVariants
      2. Single-char variants discovered inside OpenCC STPhrases (same-length phrase mappings)
      3. zhconv single-char and same-length phrase mappings
      4. Explicit Cantonese/regional overrides (for cases missing in OpenCC)
    """
    cands: dict[str, list[str]] = defaultdict(list)

    def add_cand(s: str, t: str):
        if len(s) != 1 or len(t) != 1:
            return
        if t not in cands[s]:
            cands[s].append(t)

    # 1. STCharacters + variant projection
    for s, ts in st_chars.items():
        if len(s) != 1:
            continue
        for t in ts:
            if len(t) != 1:
                continue
            if t in variant_chars:
                for vt in variant_chars[t]:
                    add_cand(s, vt)
                # Keep original t as well if it's a valid distinct char in HK/TW usage
                add_cand(s, t)
            else:
                add_cand(s, t)

    # Also include direct variant-only mappings (where s is already Traditional/shared)
    for t, vts in variant_chars.items():
        if len(t) == 1 and t not in st_chars:
            for vt in vts:
                add_cand(t, vt)
            add_cand(t, t)

    # 2. Discover extra char-level mappings from OpenCC STPhrases (same-length phrases)
    phrase_extra = defaultdict(Counter)
    for sp, tps in st_phrases.items():
        tp = tps[0]
        if len(sp) == len(tp) and len(sp) > 1:
            for sc, tc in zip(sp, tp):
                if sc != tc:
                    phrase_extra[sc][tc] += 1

    # Add frequent phrase-discovered candidates (>= 3 phrases)
    for sc, counter in phrase_extra.items():
        for tc, cnt in counter.items():
            if cnt >= 3 and tc not in cands[sc]:
                if sc not in cands:
                    add_cand(sc, sc)
                add_cand(sc, tc)

    # 3. zhconv single-char mappings
    for s, t in zhconv_map.items():
        if len(s) == 1 and len(t) == 1 and s != t:
            add_cand(s, t)

    # 4. Explicit Cantonese / HK additions
    if cantonese_extra:
        for s, ts in cantonese_extra.items():
            for t in ts:
                add_cand(s, t)

    one_to_one: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for s, ts in sorted(cands.items()):
        if len(ts) == 1:
            if ts[0] != s:
                one_to_one[s] = ts[0]
        elif len(ts) > 1:
            ambiguous[s] = ts

    return one_to_one, ambiguous


def build_t2s(
    ts_chars: dict[str, list[str]],
    hk_rev: dict[str, list[str]],
    tw_rev: dict[str, list[str]],
    ts_phrases: dict[str, list[str]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    cands: dict[str, list[str]] = defaultdict(list)

    def add_cand(t: str, s: str):
        if len(t) != 1 or len(s) != 1:
            return
        if s not in cands[t]:
            cands[t].append(s)

    # Reverse HK/TW variants first -> standard Traditional -> Simplified
    rev_all = {}
    for d in (hk_rev, tw_rev):
        for vt, ts in d.items():
            if len(vt) == 1:
                rev_all.setdefault(vt, []).extend(ts)

    for t, ss in ts_chars.items():
        if len(t) == 1:
            for s in ss:
                add_cand(t, s)

    for vt, ts in rev_all.items():
        for t in ts:
            if t in ts_chars:
                for s in ts_chars[t]:
                    add_cand(vt, s)
            else:
                add_cand(vt, t)

    # Phrase-discovered T2S ambiguities (e.g. 乾 -> 干/乾, 著 -> 着/著, 藉 -> 借/藉)
    phrase_extra = defaultdict(Counter)
    for tp, sps in ts_phrases.items():
        sp = sps[0]
        if len(tp) == len(sp) and len(tp) > 1:
            for tc, sc in zip(tp, sp):
                phrase_extra[tc][sc] += 1

    for tc, counter in phrase_extra.items():
        if len(counter) > 1:
            for sc, cnt in counter.items():
                if cnt >= 2:
                    add_cand(tc, sc)

    one_to_one: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    for t, ss in sorted(cands.items()):
        if len(ss) == 1:
            if ss[0] != t:
                one_to_one[t] = ss[0]
        elif len(ss) > 1:
            ambiguous[t] = ss

    return one_to_one, ambiguous


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    st_chars = load_opencc_dict("STCharacters.txt")
    st_phrases = load_opencc_dict("STPhrases.txt")
    ts_chars = load_opencc_dict("TSCharacters.txt")
    ts_phrases = load_opencc_dict("TSPhrases.txt")
    hk_vars = load_opencc_dict("HKVariants.txt")
    hk_rev = load_opencc_dict("HKVariantsRev.txt")
    tw_vars = load_opencc_dict("TWVariants.txt")
    tw_rev = load_opencc_dict("TWVariantsRev.txt")

    with open(ZHCONV_DICT_PATH, "r", encoding="utf-8") as f:
        zhc = json.load(f)

    zh2hk = {**zhc.get("zh2Hant", {}), **zhc.get("zh2HK", {})}
    zh2tw = {**zhc.get("zh2Hant", {}), **zhc.get("zh2TW", {})}

    # Cantonese-specific candidate additions often missed or misordered by OpenCC
    cantonese_extra = {
        "系": ["係", "系", "繫"],
        "晒": ["晒", "曬"],
        "台": ["台", "臺", "檯", "枱", "颱"],
        "着": ["着", "著"],
        "里": ["裡", "裏", "里"],
        "个": ["個", "个"],
        "只": ["隻", "只"],
        "面": ["面", "麵"],
        "干": ["乾", "幹", "干"],
        "发": ["發", "髮"],
        "后": ["後", "后"],
        "冲": ["沖", "衝"],
        "伙": ["伙", "夥"],
        "划": ["劃", "划"],
        "准": ["準", "准"],
        "钟": ["鐘", "鍾"],
        "松": ["鬆", "松"],
        "余": ["餘", "余"],
        "表": ["表", "錶"],
        "游": ["遊", "游"],
        "采": ["採", "采"],
        "折": ["折", "摺"],
        "卷": ["捲", "卷"],
        "摆": ["擺", "襬"],
        "复": ["復", "複"],
        "历": ["歷", "曆"],
        "丑": ["醜", "丑"],
        "云": ["雲", "云"],
        "借": ["借", "藉"],
        "回": ["回", "迴"],
        "布": ["布", "佈"],
        "征": ["徵", "征"],
        "板": ["板", "闆"],
        "舍": ["捨", "舍"],
        "范": ["範", "范"],
        "蒙": ["蒙", "濛", "矇"],
        "谷": ["谷", "穀"],
        "赞": ["讚", "贊"],
        "须": ["須", "鬚"],
        "咸": ["鹹", "咸"],
        "么": ["麼", "么"],
    }

    s2hk_1to1, s2hk_amb = compose_s2_variant(
        st_chars, hk_vars, st_phrases, zh2hk, cantonese_extra
    )
    s2tw_1to1, s2tw_amb = compose_s2_variant(
        st_chars, tw_vars, st_phrases, zh2tw, None
    )
    t2s_1to1, t2s_amb = build_t2s(ts_chars, hk_rev, tw_rev, ts_phrases)

    for name, o2o, amb in [
        ("s2hk", s2hk_1to1, s2hk_amb),
        ("s2tw", s2tw_1to1, s2tw_amb),
        ("t2s", t2s_1to1, t2s_amb),
    ]:
        arity = Counter(len(v) for v in amb.values())
        print(f"=== {name.upper()} ===")
        print(f"  1:1 deterministic chars : {len(o2o)}")
        print(f"  1:N ambiguous chars     : {len(amb)}  (arity: {dict(sorted(arity.items()))})")
        print(f"  total candidate slots   : {sum(len(v) for v in amb.values())}")
        out_path = OUT_DIR / f"{name}_tables.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"one_to_one": o2o, "ambiguous": amb}, f, ensure_ascii=False, indent=2)

    # Print key Cantonese chars from S2HK
    print("\n=== Key Cantonese Ambiguous Chars (S2HK) ===")
    for ch in "系晒台着里个只面干发后冲伙划准钟松余表游采":
        print(f"  {ch} -> {s2hk_amb.get(ch, s2hk_1to1.get(ch, ch))}")


if __name__ == "__main__":
    main()
