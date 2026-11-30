# anotheropencc

A zero-dependency, `mmap`-friendly **Simplified → Traditional Chinese (Hong Kong / Cantonese)** converter in pure Rust.

**[Try the Free Online Tool →](https://ming030890.github.io/anotheropencc/)** *(100% client-side in your browser — supports `.txt`/`.srt` files, zero data sent to any server)*

**Faster, 13.7× less RAM, and far more accurate than OpenCC, `zhconv`, and Fanhuaji (繁化姬).** Optimized for Hong Kong Chinese (`zh-HK` / Cantonese `yue`) and mixed-script text.

---

## Why

Essential Chinese script conversion still lacks a good lightweight converter. Dictionary converters like OpenCC silently misconvert ambiguous characters everywhere — from Gboard Cantonese voice input outputting `遊水` instead of `游水`, to post-processing open-source Chinese models like **Qwen3-ASR** that output Simplified Chinese.

---

## Examples

| Input | Expected (HK) | OpenCC `s2hk` | `zhconv` `zh-hk` | **`anotheropencc`** |
|---|---|---|---|---|
| `游唔游水` | `游唔游水` | `遊唔游水` ❌ | `遊唔遊水` ❌ | **`游唔游水`** ✅ |
| `冲唔冲凉` | `沖唔沖涼` | `衝唔沖涼` ❌ | `衝唔衝涼` ❌ | **`沖唔沖涼`** ✅ |
| `干唔干净` | `乾唔乾淨` | `幹唔乾淨` ❌ | `幹唔乾淨` ❌ | **`乾唔乾淨`** ✅ |
| `佢系咪已经 send 咗 email` | `佢係咪已經 send 咗 email` | `佢系咪已經 send 咗 email` ❌ | `佢系咪已經 send 咗 email` ❌ | **`佢係咪已經 send 咗 email`** ✅ |
| `我做晒功课喇` | `我做晒功課喇` | `我做曬功課喇` ❌ | `我做曬功課喇` ❌ | **`我做晒功課喇`** ✅ |
| `余文乐系香港演员` | `余文樂係香港演員` | `余文樂系香港演員` ❌ | `餘文樂系香港演員` ❌ | **`余文樂係香港演員`** ✅ |
| `陶杰` / `周杰伦` / `李连杰` | `陶傑` / `周杰倫` / `李連杰` | ✅ | ✅ | **`陶傑` / `周杰倫` / `李連杰`** ✅ |

---

## Benchmarks

### Speed & Memory (Apple Silicon, Single-Thread)

| System | Peak RSS | Throughput | Load Time | Size |
|---|---:|---:|---:|---|
| Native C++ `OpenCC 1.4.2` | 43.6 MB | 0.71M chars/s | ~40 ms | — |
| `zhconv` | 43.0 MB | 3.58M chars/s | ~15 ms | — |
| **`anotheropencc` (Rust `mmap` INT8)** | **3.17 MB** | **4.16M chars/s** | **0.09 ms** | **344 KB bin + 1.97 MB `.aocc`** |

### Accuracy (Ambiguous-Char Acc / **Multi-Sense Macro-F1**)

| System | Minimal Pairs (95) | Common Voice `yue` (1,206) | Colloquial Cantonese (2k) |
|---|---:|---:|---:|
| `hanziconv` | 60.5% / **30.4%** | 80.8% / **33.5%** | 75.0% / **30.4%** |
| `chinese-converter` | 68.7% / **60.7%** | 63.8% / **43.6%** | 72.3% / **58.7%** |
| `zhconv (zh-hk)` | 70.8% / **66.3%** | 65.3% / **58.1%** | 73.1% / **64.4%** |
| `OpenCC (s2hk)` | 74.8% / **71.7%** | 68.7% / **69.6%** | 74.3% / **66.5%** |
| `Fanhuaji / 繁化姬` | 85.0% / **88.5%** | 70.2% / **68.0%** | 76.6% / **70.9%** |
| **`anotheropencc v7`** *(best for ASR/spoken)* | **95.2%** / **88.5%** | **99.5% / 88.4%** | **98.5% / 88.6%** |
| **`anotheropencc v8`** *(best for mixed/web)* | 94.6% / **90.8%** | 99.3% / **87.7%** | 98.3% / **84.4%** |

---

## Quick Start

```bash
cd rust && RUSTFLAGS="-C target-cpu=native" cargo build --release
printf "游唔游水\n佢系咪已经 send 咗 email\n" | ./target/release/anotheropencc ../models/s2hk_v7_surgical.aocc
```

```rust
use anotheropencc::{Converter, MmapFile};

let mmap = MmapFile::open("models/s2hk_v7_surgical.aocc")?;
let conv = Converter::from_bytes(mmap.as_bytes())?;
assert_eq!(conv.convert("游唔游水"), "游唔游水");
```

**Design:** 1:1 chars (~90%+) use a flat $O(1)$ table; only the ~259 ambiguous 1:N chars run a tiny NEON INT8 `±4` window MLP + hashed local n-gram residual, strictly masked to valid candidates (zero hallucination, zero external ML runtimes).

## License

MIT
