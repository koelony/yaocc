#!/usr/bin/env python3
"""
Experiment 0: Build permanent held-out eval sets (Wiki-Yue + Minimal-Pair Stress Test)
and benchmark OpenCC (s2hk) and zhconv (zh-hk) baselines.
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


ROOT = Path(__file__).resolve().parent.parent
TABLES_PATH = ROOT / "tables" / "s2hk_tables.json"
EVAL_DIR = ROOT / "eval"

# Curated minimal pairs: (Simplified input, Expected HK Traditional, focus_char, tag)
MINIMAL_PAIRS = [
    # 系 -> 係 / 系 / 繫
    ("佢系我同学", "佢係我同學", "系", "yue"),
    ("呢个系咪你嘅", "呢個係咪你嘅", "系", "yue"),
    ("今日天气真系好好", "今日天氣真係好好", "系", "yue"),
    ("佢系咪已经 send 咗 email", "佢係咪已經 send 咗 email", "系", "yue_cs"),
    ("我唔系好明你讲乜", "我唔係好明你講乜", "系", "yue"),
    ("系呀我听日唔返工", "係呀我聽日唔返工", "系", "yue"),
    ("佢读计算机系", "佢讀計算機系", "系", "formal"),
    ("太阳系有八大行星", "太陽系有八大行星", "系", "formal"),
    ("呢个系统好快", "呢個系統好快", "系", "formal"),
    ("我哋保持联系", "我哋保持聯繫", "系", "formal"),
    ("同佢有密切关系", "同佢有密切關係", "系", "formal"),
    ("帮我系好鞋带", "幫我繫好鞋帶", "系", "formal"),
    ("请系上安全带", "請繫上安全帶", "系", "formal"),
    # 晒 -> 晒 / 曬
    ("我做晒功课喇", "我做晒功課喇", "晒", "yue"),
    ("啲嘢食晒未", "啲嘢食晒未", "晒", "yue"),
    ("唔该晒你帮手", "唔該晒你幫手", "晒", "yue"),
    ("佢去咗沙滩晒太阳", "佢去咗沙灘曬太陽", "晒", "yue"),
    ("今日好猛太阳啱晒衫", "今日好猛太陽啱曬衫", "晒", "yue"),
    ("唔好暴晒太耐", "唔好暴曬太耐", "晒", "formal"),
    # 着 -> 着 / 著
    ("今日好冻要着多件衫", "今日好凍要着多件衫", "着", "yue"),
    ("我着紧对波鞋", "我着緊對波鞋", "着", "yue"),
    ("佢系著名作家", "佢係著名作家", "着", "formal"),
    ("呢本着作好出名", "呢本著作好出名", "着", "formal"),
    ("效果好显着", "效果好顯著", "着", "formal"),
    # 台 -> 台 / 臺 / 檯 / 枱 / 颱
    ("帮我 book 张台食饭", "幫我 book 張枱食飯", "台", "yue_cs"),
    ("张台上面有杯水", "張枱上面有杯水", "台", "yue"),
    ("听日有台风打过嚟", "聽日有颱風打過嚟", "台", "yue"),
    ("我下个月去台湾旅行", "我下個月去台灣旅行", "台", "hk"),
    ("佢上台讲咗几句", "佢上台講咗幾句", "台", "hk"),
    # 发 -> 發 / 髮
    ("我听日去剪头发", "我聽日去剪頭髮", "发", "yue"),
    ("佢一头白发", "佢一頭白髮", "发", "formal"),
    ("呢度发生咗咩事", "呢度發生咗咩事", "发", "yue"),
    ("我发咗个 message 俾你", "我發咗個 message 俾你", "发", "yue_cs"),
    # 干 -> 乾 / 幹 / 干
    ("件衫干咗未呀", "件衫乾咗未呀", "干", "yue"),
    ("今日天气好干燥", "今日天氣好乾燥", "干", "formal"),
    ("呢间房好干净", "呢間房好乾淨", "干", "yue"),
    ("佢好能干", "佢好能幹", "干", "formal"),
    ("唔好干涉人哋私事", "唔好干涉人哋私事", "干", "formal"),
    ("饼干好好食", "餅乾好好食", "干", "yue"),
    # 后 -> 後 / 后
    ("我哋之后再倾", "我哋之後再傾", "后", "yue"),
    ("佢排喺最后面", "佢排喺最後面", "后", "yue"),
    ("英国皇后嚟过香港", "英國皇后嚟過香港", "后", "formal"),
    ("天后站落车", "天后站落車", "后", "hk"),
    # 只 -> 隻 / 只
    ("我屋企养咗两只猫", "我屋企養咗兩隻貓", "只", "yue"),
    ("呢只手表好靓", "呢隻手錶好靚", "只", "yue"),
    ("我只系想问吓", "我只係想問吓", "只", "yue"),
    ("得返一只船", "得返一隻船", "只", "yue"),
    # 面 -> 面 / 麵
    ("我想食一碗云吞面", "我想食一碗雲吞麵", "面", "yue"),
    ("买个面包做早餐", "買個麵包做早餐", "面", "yue"),
    ("佢喺出面等你", "佢喺出面等你", "面", "yue"),
    ("今日要同老板见面", "今日要同老闆見面", "面", "yue"),
    # 里 -> 裡/裏 / 里
    ("个袋里面有银包", "個袋裡面有銀包", "里", "yue"),
    ("由呢度去机场有三十公里", "由呢度去機場有三十公里", "里", "formal"),
    ("佢系我嘅邻里", "佢係我嘅鄰里", "里", "formal"),
    # 表 -> 表 / 錶
    ("佢戴住只劳力士手表", "佢戴住隻勞力士手錶", "表", "yue"),
    ("填好张表格交俾我", "填好張表格交俾我", "表", "yue"),
    ("佢表现得好好", "佢表現得好好", "表", "yue"),
    # 冲 -> 沖 / 衝
    ("我返去冲个凉先", "我返去沖個涼先", "冲", "yue"),
    ("帮我冲杯奶茶", "幫我沖杯奶茶", "冲", "yue"),
    ("唔好咁冲动", "唔好咁衝動", "冲", "yue"),
    ("佢哋发生冲突", "佢哋發生衝突", "冲", "formal"),
    # 钟 -> 鐘 / 鍾
    ("我好钟意食点心", "我好鍾意食點心", "钟", "yue"),
    ("等咗你半个钟", "等咗你半個鐘", "钟", "yue"),
    ("闹钟未响", "鬧鐘未響", "钟", "yue"),
    # 松 -> 鬆 / 松
    ("听日放假好轻松", "聽日放假好輕鬆", "松", "yue"),
    ("条鞋带松咗", "條鞋帶鬆咗", "松", "yue"),
    ("山上好多松树", "山上好多松樹", "松", "formal"),
    # 准 -> 準 / 准
    ("你准备好了未", "你準備好了未", "准", "yue"),
    ("佢好准时到", "佢好準時到", "准", "yue"),
    ("政府批准咗个申请", "政府批准咗個申請", "准", "formal"),
    # 游 -> 遊 / 游
    ("我听日去游水", "我聽日去游水", "游", "yue"),
    ("我哋去日本旅游", "我哋去日本旅遊", "游", "yue"),
    ("呢个游戏好好玩", "呢個遊戲好好玩", "游", "yue"),
    # 划 -> 劃 / 划
    ("我哋去划艇", "我哋去划艇", "划", "yue"),
    ("个计划好完善", "個計劃好完善", "划", "formal"),
    # 复 -> 復 / 複
    ("呢条问题好复杂", "呢條問題好複雜", "复", "yue"),
    ("佢好快就康复", "佢好快就康復", "复", "formal"),
    ("唔好重复问同一件事", "唔好重複問同一件事", "复", "yue"),
    # 历 -> 歷 / 曆
    ("香港历史博物馆", "香港歷史博物館", "历", "hk"),
    ("今日系农历新年", "今日係農曆新年", "历", "hk"),
    # 须 -> 須 / 鬚
    ("你必须准时交功课", "你必須準時交功課", "须", "formal"),
    ("佢留咗好多胡须", "佢留咗好多鬍鬚", "须", "yue"),
    # 借 -> 借 / 藉
    ("可唔可以借支笔俾我", "可唔可以借支筆俾我", "借", "yue"),
    ("佢借机离开", "佢藉機離開", "借", "formal"),
]


def split_bucket(text: str) -> str:
    """Deterministic hash split: 80% train, 10% val, 10% test."""
    h = int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 10:
        return "test"
    elif h < 20:
        return "val"
    return "train"


def clean_sentences(article_text: str) -> list[str]:
    sents = re.split(r"(?<=[。！？\n])", article_text)
    out = []
    for s in sents:
        s = s.strip()
        if 8 <= len(s) <= 120:
            # Must contain CJK
            cjk = sum(1 for c in s if 0x4E00 <= ord(c) <= 0x9FFF)
            if cjk >= 6:
                out.append(s)
    return out


def eval_converter(
    name: str,
    fn,
    pairs: list[tuple[str, str]],
    ambiguous_set: set[str],
):
    total_chars = 0
    correct_chars = 0
    amb_total = 0
    amb_correct = 0
    amb_sent_total = 0
    amb_sent_exact = 0
    char_stats = defaultdict(lambda: [0, 0])  # [correct, total]
    err_examples = defaultdict(Counter)

    t0 = time.perf_counter()
    for src, tgt in pairs:
        pred = fn(src)
        if len(pred) != len(tgt):
            # Length mismatch (e.g. phrase length change in zhconv) -> count sentence wrong, align up to min len
            n = min(len(pred), len(tgt), len(src))
        else:
            n = len(src)

        sent_has_amb = False
        sent_ok = (len(pred) == len(tgt))
        for i in range(n):
            sc, tc, pc = src[i], tgt[i], pred[i]
            total_chars += 1
            if pc == tc:
                correct_chars += 1
            if sc in ambiguous_set:
                sent_has_amb = True
                amb_total += 1
                char_stats[sc][1] += 1
                if pc == tc:
                    amb_correct += 1
                    char_stats[sc][0] += 1
                else:
                    sent_ok = False
                    err_examples[sc][(tc, pc)] += 1
        if sent_has_amb:
            amb_sent_total += 1
            if sent_ok:
                amb_sent_exact += 1
    elapsed = time.perf_counter() - t0

    print(f"\n--- {name} ---")
    print(f"  Overall Char Acc         : {correct_chars}/{total_chars} ({100*correct_chars/max(1,total_chars):.3f}%)")
    print(f"  Ambiguous Char Acc (ACA) : {amb_correct}/{amb_total} ({100*amb_correct/max(1,amb_total):.3f}%)")
    print(f"  Ambiguous Sent Exact     : {amb_sent_exact}/{amb_sent_total} ({100*amb_sent_exact/max(1,amb_sent_total):.2f}%)")
    print(f"  Speed (Python)           : {total_chars/elapsed:,.0f} chars/sec ({elapsed*1000:.1f} ms)")

    # Top error chars by absolute error count
    err_ranked = sorted(
        [(tot - cor, sc, cor, tot) for sc, (cor, tot) in char_stats.items() if tot > cor],
        reverse=True,
    )
    print("  Top Error Chars:")
    for errs, sc, cor, tot in err_ranked[:12]:
        top_conf = err_examples[sc].most_common(2)
        conf_str = ", ".join(f"{t}->{p}:{n}" for (t, p), n in top_conf)
        print(f"    {sc}: {cor}/{tot} ({100*cor/tot:.1f}%) | errs={errs} [{conf_str}]")


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_PATH, "r", encoding="utf-8") as f:
        tables = json.load(f)
    amb_set = set(tables["ambiguous"].keys())

    # 1. Save minimal pairs
    mp_path = EVAL_DIR / "minimal_pairs_s2hk.jsonl"
    with open(mp_path, "w", encoding="utf-8") as f:
        for src, tgt, ch, tag in MINIMAL_PAIRS:
            assert len(src) == len(tgt), f"Length mismatch: {src} vs {tgt}"
            f.write(json.dumps({"src": src, "tgt": tgt, "focus": ch, "tag": tag}, ensure_ascii=False) + "\n")

    # 2. Build held-out Wiki-Yue test set (2,000 sentences from deterministic test split)
    t2s = opencc.OpenCC("t2s")
    s2hk = opencc.OpenCC("s2hk")
    wiki_test_path = EVAL_DIR / "wiki_yue_test.jsonl"

    wiki_pairs: list[tuple[str, str]] = []
    if wiki_test_path.exists():
        with open(wiki_test_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                wiki_pairs.append((row["src"], row["tgt"]))
    else:
        print("Streaming ming030890/wiki-yue-high-quality to build held-out test set...")
        ds = load_dataset("ming030890/wiki-yue-high-quality", split="train", streaming=True)
        seen = set()
        for row in ds:
            for sent in clean_sentences(row["text"]):
                if split_bucket(sent) != "test" or sent in seen:
                    continue
                simp = t2s.convert(sent)
                if len(simp) != len(sent):
                    continue
                # Ensure every ambiguous char's ground truth is in our candidate set
                valid = True
                has_amb = False
                for sc, tc in zip(simp, sent):
                    if sc in amb_set:
                        has_amb = True
                        if tc not in tables["ambiguous"][sc]:
                            valid = False
                            break
                if valid and has_amb:
                    seen.add(sent)
                    wiki_pairs.append((simp, sent))
                    if len(wiki_pairs) >= 2000:
                        break
            if len(wiki_pairs) >= 2000:
                break
        with open(wiki_test_path, "w", encoding="utf-8") as f:
            for src, tgt in wiki_pairs:
                f.write(json.dumps({"src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
        print(f"Saved {len(wiki_pairs)} held-out Wiki-Yue test sentences to {wiki_test_path}")

    mp_pairs = [(src, tgt) for src, tgt, _, _ in MINIMAL_PAIRS]

    print("\n==========================================")
    print(f"BENCHMARK 1: Minimal-Pair Stress Test ({len(mp_pairs)} sents)")
    print("==========================================")
    eval_converter("OpenCC (s2hk)", s2hk.convert, mp_pairs, amb_set)
    eval_converter("zhconv (zh-hk)", lambda s: zhconv.convert(s, "zh-hk"), mp_pairs, amb_set)

    print("\n==========================================")
    print(f"BENCHMARK 2: Held-Out Wiki-Yue Test ({len(wiki_pairs)} sents)")
    print("==========================================")
    eval_converter("OpenCC (s2hk)", s2hk.convert, wiki_pairs, amb_set)
    eval_converter("zhconv (zh-hk)", lambda s: zhconv.convert(s, "zh-hk"), wiki_pairs, amb_set)


if __name__ == "__main__":
    main()
