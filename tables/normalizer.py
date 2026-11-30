#!/usr/bin/env python3
"""
Frequency-grounded Hong Kong popular-form normalizer (46 safe-to-merge groups).
- Canonical winner in each group is grounded in words.hk `charcount.json` (Nov 2026).
- The 11 context-sensitive pairs (煙/菸, 吃/喫, 岳/嶽, 幹/榦, 只/衹, 枱/檯, 台/臺,
  淒/悽, 嘩/譁, 醃/腌, 厘/釐) are intentionally EXCLUDED and handled contextually by the model.
- Eval scripts apply `normalize_popular` identically to all baselines and our model.
"""

# 46 safe-to-merge groups; first char = words.hk frequency winner
EQUIV_GROUPS: list[tuple[str, ...]] = [
    # 31 pure Unicode glyph duplicates
    ("為", "爲"),
    ("眾", "衆"),
    ("偽", "僞"),
    ("溫", "温"),
    ("衛", "衞"),
    ("說", "説"),
    ("戶", "户"),
    ("啟", "啓"),
    ("麵", "麪"),
    ("裡", "裏"),
    ("搵", "揾"),
    ("兌", "兑"),
    ("峰", "峯"),
    ("真", "眞"),
    ("群", "羣"),
    ("污", "汚"),
    ("線", "綫"),
    ("鉤", "鈎"),
    ("床", "牀"),
    ("閱", "閲"),
    ("悅", "悦"),
    ("脫", "脱"),
    ("稅", "税"),
    ("銳", "鋭"),
    ("蔥", "葱"),
    ("鏽", "銹"),
    ("蘊", "藴"),
    ("臥", "卧"),
    ("囪", "囱"),
    ("豔", "艷"),
    ("鑑", "鑒"),
    # 15 safe orthographic groups (frequency-grounded from words.hk)
    ("抬", "擡"),
    ("僱", "雇"),
    ("濕", "溼"),
    ("秘", "祕"),
    ("灶", "竈"),
    ("糭", "糉", "粽"),
    ("痴", "癡"),
    ("勳", "勛"),
    ("弦", "絃"),
    ("壎", "塤"),
    ("恤", "卹"),
    ("掛", "挂"),
    ("拐", "枴", "柺"),
    ("稜", "棱"),
    ("踴", "踊"),
]

TO_POPULAR: dict[str, str] = {}
for group in EQUIV_GROUPS:
    popular = group[0]
    for ch in group[1:]:
        TO_POPULAR[ch] = popular

POPULAR_TRANS = str.maketrans(TO_POPULAR)


def normalize_popular(text: str) -> str:
    """Normalize the 46 safe variant groups to their words.hk popular HK form."""
    return text.translate(POPULAR_TRANS)


if __name__ == "__main__":
    print(f"Loaded {len(EQUIV_GROUPS)} safe groups ({len(TO_POPULAR)} variant -> popular mappings).")
