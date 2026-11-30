# anotheropencc

A tiny, zero-dependency, `mmap`-friendly **Simplified → Traditional Chinese (Hong Kong / Cantonese)** converter in pure Rust — **faster, lower memory, and dramatically more accurate than OpenCC, `zhconv`, and Fanhuaji (繁化姬)**.

> **Optimized for Hong Kong Traditional Chinese (`zh-HK` / Cantonese `yue`) and mixed-script text.**

---

## Why I Built This

I was surprised that a basic, essential building block like Simplified ↔ Traditional Chinese conversion still doesn't have a great lightweight solution — especially for Hong Kong Cantonese.

You see misconverted Chinese everywhere in day-to-day life because dictionary-based converters (like OpenCC, the go-to default) silently get ambiguous characters wrong, and those errors propagate into keyboards, subtitles, apps, and datasets. For example, even Gboard's Cantonese voice input outputs `遊水` (likely an OpenCC-style conversion artifact) instead of `游水`.

This matters even more today because many strong open-source AI models (such as **Qwen3-ASR**) come from China and default to Simplified Chinese output. Post-processing their output with OpenCC `s2hk` introduces a wave of false errors (as [Koelony's Cantonese ASR audit](https://koelony.com/blog/zh-hk/building-hk-cantonese-asr-v1/) documented: `系` alone failed over 2,200 times in one pass).

---

## Real-World Examples

Dictionary longest-match fails whenever a phrase isn't in the static trie — especially in Cantonese `A-not-A` (`V-唔-V`) constructions, colloquial particles, English code-switching, and proper nouns:

| Simplified Input | Expected (HK) | `OpenCC (s2hk)` | `zhconv (zh-hk)` | **`anotheropencc` (Rust)** |
|---|---|---|---|---|
| `游唔游水` | `游唔游水` | `遊唔游水` ❌ | `遊唔遊水` ❌ | **`游唔游水`** ✅ |
| `冲唔冲凉` | `沖唔沖涼` | `衝唔沖涼` ❌ | `衝唔衝涼` ❌ | **`沖唔沖涼`** ✅ |
| `干唔干净` | `乾唔乾淨` | `幹唔乾淨` ❌ | `幹唔乾淨` ❌ | **`乾唔乾淨`** ✅ |
| `系唔系呀` | `係唔係呀` | `系唔系呀` ❌ | `系唔系呀` ❌ | **`係唔係呀`** ✅ |
| `佢系咪已经 send 咗 email` | `佢係咪已經 send 咗 email` | `佢系咪已經 send 咗 email` ❌ | `佢系咪已經 send 咗 email` ❌ | **`佢係咪已經 send 咗 email`** ✅ |
| `我做晒功课喇` | `我做晒功課喇` | `我做曬功課喇` ❌ | `我做曬功課喇` ❌ | **`我做晒功課喇`** ✅ |
| `余文乐系香港演员` | `余文樂係香港演員` | `余文樂系香港演員` ❌ | `餘文樂系香港演員` ❌ | **`余文樂係香港演員`** ✅ |
| `陶杰今日写咗篇专栏` | `陶傑今日寫咗篇專欄` | `陶傑今日寫咗篇專欄` ✅ | `陶傑今日寫咗篇專欄` ✅ | **`陶傑今日寫咗篇專欄`** ✅ |
| `周杰伦嚟香港开演唱会` | `周杰倫嚟香港開演唱會` | `周杰倫嚟香港開演唱會` ✅ | `周杰倫嚟香港開演唱會` ✅ | **`周杰倫嚟香港開演唱會`** ✅ |
| `李连杰拍过好多功夫片` | `李連杰拍過好多功夫片` | `李連杰拍過好多功夫片` ✅ | `李連杰拍過好多功夫片` ✅ | **`李連杰拍過好多功夫片`** ✅ |
| `计算机系` | `計算機系` | `計算機系` ✅ | `計算機系` ✅ | **`計算機系`** ✅ |

---

## Benchmarks

### 1. Speed & Memory (Apple Silicon, Single-Thread)

| System | Peak RSS | Throughput | Latency / Sent | Startup / Load | Footprint |
|---|---:|---:|---:|---:|---|
| **Native C++ `OpenCC 1.4.2` (`s2hk`)** | 43.6 MB | 706,135 chars/sec | 28.2 µs | ~40 ms | — |
| **`zhconv` (`zh-hk`)** | 43.0 MB | 3,578,296 chars/sec | 5.6 µs | ~15 ms | — |
| **`anotheropencc` (Rust `mmap` + NEON INT8)** | **3.17 MB** (**13.7× less**) | **4,164,338 chars/sec** (**5.9× / 1.16× faster**) | **4.8 µs** | **0.094 ms** | **344 KB bin + 1.97 MB `.aocc`** |

### 2. Accuracy (Ambiguous-Char Accuracy / Sentence Exact / **Multi-Sense Macro-F1**)

Evaluated strictly on **ambiguous 1:N characters** (so easy 1:1 characters don't inflate accuracy), with `words.hk`-grounded Unicode glyph equivalence applied identically to every system:

| System | Hand-Verified Golden (95 sents) *(ACA / SentExact / **Multi-F1**)* | Common Voice 21 `yue` Golden (1,206 sents) *(ACA / SentExact / **Multi-F1**)* | Colloquial Cantonese Golden (2,000 sents) *(ACA / SentExact / **Multi-F1**)* |
|---|---|---|---|
| `hanziconv` | 60.5% / 45.2% / **30.36%** | 80.8% / 72.1% / **33.45%** | 75.0% / 59.7% / **30.36%** |
| `chinese-converter` | 68.7% / 61.3% / **60.71%** | 63.8% / 49.2% / **43.64%** | 72.3% / 55.7% / **58.66%** |
| `zhconv (zh-hant)` | 71.4% / 66.7% / **67.73%** | 64.6% / 49.3% / **54.31%** | 72.7% / 55.6% / **62.16%** |
| `zhconv (zh-hk)` | 70.8% / 65.6% / **66.34%** | 65.3% / 50.2% / **58.06%** | 73.1% / 56.2% / **64.44%** |
| `OpenCC (s2t)` | 75.5% / 67.7% / **73.12%** | 67.9% / 53.8% / **69.56%** | 73.9% / 57.2% / **66.29%** |
| `OpenCC (s2hk)` | 74.8% / 66.7% / **71.73%** | 68.7% / 54.6% / **69.56%** | 74.3% / 57.6% / **66.53%** |
| `Fanhuaji / 繁化姬 (Hongkong)` | 85.0% / 82.8% / **88.47%** | 70.2% / 55.1% / **68.03%** | 76.6% / 60.9% / **70.90%** |
| **`anotheropencc v7` (Rust)** | **95.2% / 92.5%** / **88.45%** | **99.5% / 99.1% / 88.39%** | **98.5% / 97.1% / 88.60%** |
| **`anotheropencc v8` (Rust)** | 94.6% / 91.4% / **90.75%** | 99.3% / 98.8% / **87.74%** | 98.3% / 96.8% / **84.43%** |

- **`models/s2hk_v7_surgical.aocc`** — Best for spoken Cantonese & ASR post-processing (`99.45%` ACA / `99.09%` SentExact on Common Voice `yue`).
- **`models/s2hk_v8_web.aocc`** — Best for mixed formal + HK web text & minimal pairs (`90.75%` Multi-Sense F1).

---

## How It Works

Over **90%** of Simplified → Traditional Chinese character mappings are deterministic **1:1**. Only **~259** characters have genuine 1:N semantic ambiguity (`系 → 係/系/繫`, `晒 → 晒/曬`, `发 → 發/髮`, `干 → 乾/幹/干`, `台 → 台/臺/枱/檯/颱`, etc.).

1. **Fast-path $O(1)$ lookup:** Every CJK character in `0x4E00..=0x9FFF` is checked via a flat 82 KB array (`cjk_conv_lut`). If a sentence has no ambiguous characters, zero neural compute runs.
2. **1:1 pre-pass before context lookup:** All deterministic 1:1 neighbors are converted to Traditional first, making the context window **mixed-script invariant** and aligning directly with Traditional Cantonese character embeddings.
3. **Tiny NEON INT8 local-window MLP + Hashed N-gram Residual:** Only at ambiguous positions, we look up the `±4` neighbor embeddings (`64d` INT8), run a `128 → 64` ReLU MLP (ARM64 NEON `vdotq_s32` 4-row unrolled) + 7 hashed local n-gram residual lookups, and mask logits strictly to that character's valid candidates (**zero hallucination, strictly length-preserving**).
4. **Zero-copy `mmap` binary (`AOCC03`):** All arrays are 64-byte aligned in the `.aocc` file. The Rust crate has **zero external dependencies** (no ONNX, no TFLite, no PyTorch) and borrows slices directly from `mmap`.

---

## Quick Start (Rust)

### Build & Run CLI
```bash
cd rust
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Convert stdin -> stdout
printf "游唔游水\n佢系咪已经 send 咗 email\n陶杰今日写咗篇专栏\n" \
  | ./target/release/anotheropencc ../models/s2hk_v7_surgical.aocc
```

### Use as a Rust Library
```rust
use anotheropencc::{Converter, MmapFile, Scratch};

let mmap = MmapFile::open("models/s2hk_v7_surgical.aocc")?;
let conv = Converter::from_bytes(mmap.as_bytes())?;

// One-shot
let out = conv.convert("游唔游水");
assert_eq!(out, "游唔游水");

// Zero-allocation reuse in a tight loop
let mut scratch = Scratch::default();
let mut buf = String::new();
conv.convert_into("佢系咪已经 send 咗 email", &mut scratch, &mut buf);
assert_eq!(buf, "佢係咪已經 send 咗 email");
```

---

## Hong Kong Variant Normalization

The 46 pure Unicode glyph / safe orthographic groups in [tables/normalizer.py](tables/normalizer.py) are frequency-grounded using [words.hk `charcount.json`](https://words.hk/faiman/analysis/charcount.json) (e.g. `僱 ← 雇`, `勳 ← 勛`, `糭 ← 糉/粽`, `為 ← 爲`, `裡 ← 裏`, `搵 ← 揾`), while 11 context-sensitive pairs (`煙/菸`, `吃/喫`, `岳/嶽`, `幹/榦`, `只/衹`, `枱/檯`, `台/臺`, `淒/悽`, `嘩/譁`, `醃/腌`, `厘/釐`) are intentionally kept distinct for contextual disambiguation.

---

## License

MIT License — see [LICENSE](LICENSE).
