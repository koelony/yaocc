# yaocc (Yet Another OpenCC)

Koelony fork of [anotheropencc by ming030890](https://github.com/ming030890/anotheropencc/tree/b28074beb7329edb5dbf3247ad6a0b1a8c0989e8), based on commit `b28074b`. Our Rust crate adds Windows support, optional aligned model embedding and cross-platform conversion tests. The AOCC04 model is unchanged. See [credits](CREDITS.md).

For manual upstream updates, add `upstream` pointing to the linked repository, run `git fetch upstream`, review the diff, then cherry-pick selected commits or merge a reviewed revision. Upstream changes never land automatically.

## Upstream overview

**English** | [繁體中文（香港）](README.zh-HK.md)

**Stop turning correct Cantonese into incorrect Traditional Chinese.**

The **fastest, most accurate** **bidirectional** Simplified ⇄ Traditional Chinese (Hong Kong / Cantonese) converter — pure Rust & TypeScript, zero dependencies, single 2.18 MB `mmap` neural model.

**[Try the Free Online Converter →](https://ming030890.github.io/anotheropencc/)** — 100% client-side, supports `.txt`/`.srt`, no uploads.

---

## Why another converter?

I've been seeing too many incorrect Chinese conversions in everyday applications, particularly Cantonese voice input and AI-generated text. Many of these errors appear to come from existing Simplified-to-Traditional converters.

Traditional Chinese conversion isn't just character replacement. The correct character depends on context, especially in colloquial Hong Kong Cantonese.

For example, OpenCC can turn perfectly natural `冲唔冲凉` into `衝唔沖涼`, or `干唔干净` into `幹唔乾淨`.

I built `anotheropencc` to fix these mistakes without sacrificing speed or requiring a heavyweight language model.

## Why use it?

- **Most accurate:** 98.5% ambiguous-character accuracy (88.1% Macro-F1) on colloquial Cantonese, and **94.1% Macro-F1** on minimal pairs — beating OpenCC, `zhconv-rs`, and Fanhuaji (繁化姬).
- **Hong Kong-focused:** Handles everyday Cantonese, names, and mixed Chinese–English text, plus bidirectional `hk2s`.
- **Fastest & lightest:** **2.98 MB peak RAM** (2.7× less than `zhconv-rs`, 14.6× less than OpenCC), **39.8M chars/s** (`s2hk`) and **155.1M chars/s** (`hk2s` — **4.6× faster than `zhconv-rs`**), and **< 0.1 ms** cold start (**97× faster than `zhconv-rs`**) — all while running a real neural network.
- **Easy to integrate:** Zero external dependencies (0 crates vs 59 for `zhconv-rs`), pure Rust & TypeScript, `mmap`-friendly.

## Examples

| Input | OpenCC `s2hk` | `anotheropencc` |
|---|---|---|
| `冲唔冲凉` | `衝唔沖涼` ❌ | **`沖唔沖涼`** ✅ |
| `干唔干净` | `幹唔乾淨` ❌ | **`乾唔乾淨`** ✅ |
| `系唔系呀` | `系唔系呀` ❌ | **`係唔係呀`** ✅ |
| `佢系咪已经 send 咗 email` | `佢系咪已經 send 咗 email` ❌ | **`佢係咪已經 send 咗 email`** ✅ |
| `我做晒功课喇` | `我做曬功課喇` ❌ | **`我做晒功課喇`** ✅ |
| `余文乐系香港演员` | `余文樂系香港演員` ❌ | **`余文樂係香港演員`** ✅ |

## Benchmarks

### Accuracy — Ambiguous-Character Accuracy / Macro-F1

| Converter | Minimal Pairs (95) | Common Voice `yue` (1,206) | Colloquial Cantonese (2k) |
|---|---:|---:|---:|
| `zhconv` / `zhconv-rs` | 70.8% / 66.3% | 65.3% / 58.1% | 73.1% / 64.4% |
| `OpenCC` | 74.8% / 71.7% | 68.7% / 69.6% | 74.3% / 66.5% |
| `Fanhuaji` | 85.0% / 88.5% | 70.2% / 68.0% | 76.6% / 70.9% |
| **`anotheropencc`** | **94.6% / 94.1%** | **98.8% / 83.8%** | **98.5% / 88.1%** |

### Speed & Memory — Apple Silicon, Single-Threaded

| Converter | Peak RAM | Throughput | Cold Load | Dependencies |
|---|---:|---:|---:|---:|
| OpenCC 1.4.2 (C++) | 43.6 MB | 0.71M chars/s | ~40 ms | C++ / marisa |
| `zhconv` (Python) | 43.0 MB | 3.58M chars/s | ~15 ms | Python |
| `zhconv-rs` (Rust) | 8.11 MB | 33.4M chars/s | 8.76 ms | 59 crates |
| **`anotheropencc` (`s2hk`)** | **2.98 MB** | **39.8M chars/s** | **0.09 ms** | **0 crates** |
| **`anotheropencc` (`hk2s`)** | **2.09 MB** | **155.1M chars/s** | **0.05 ms** | **0 crates** |

## Quick Start

```bash
cd rust && RUSTFLAGS="-C target-cpu=native" cargo build --release
printf "冲唔冲凉\n佢系咪已经 send 咗 email\n" | ./target/release/anotheropencc ../models/anotheropencc.aocc
printf "乾隆皇帝去過江南，呢間房好乾淨\n" | ./target/release/anotheropencc ../models/anotheropencc.aocc --hk2s
```

```rust
use anotheropencc::{Converter, MmapFile};

let mmap = MmapFile::open("models/anotheropencc.aocc")?;
let conv = Converter::from_bytes(mmap.as_bytes())?;
assert_eq!(conv.s2hk("冲唔冲凉"), "沖唔沖涼");
assert_eq!(conv.hk2s("乾隆皇帝去過江南，呢間房好乾淨"), "乾隆皇帝去过江南，呢间房好干净");
```

**Python** (zero dependencies via `ctypes`, `20.8M chars/s` `s2hk` / `40.9M chars/s` `hk2s` batch throughput — see [`python/`](python/)):

```bash
pip install -e python/
```

```python
from anotheropencc import Converter

with Converter() as conv:
    conv.s2hk("冲唔冲凉")                                   # "沖唔沖涼"
    conv.hk2s("皇后像後邊等")                                # "皇后像后边等"
    conv.s2hk_batch(["冲唔冲凉", "干唔干净"])                 # ["沖唔沖涼", "乾唔乾淨"]
    conv.convert_jsonl("in.jsonl", "out.jsonl", fields=["text", "response"])
```

**TypeScript / JavaScript** (Node.js, Bun, Deno, or Browser — zero dependencies, see [`ts/`](ts/)):

```ts
import fs from "node:fs";
import { AoccConverter } from "./ts/src/index.ts";

const conv = AoccConverter.fromBytes(fs.readFileSync("models/anotheropencc.aocc"));
console.log(conv.s2hk("冲唔冲凉")); // 沖唔沖涼
console.log(conv.hk2s("乾隆皇帝去過江南，呢間房好乾淨")); // 乾隆皇帝去过江南，呢间房好干净
```

## How it works

Unambiguous characters use a fast $O(1)$ lookup table. Only ~259 ambiguous characters require a tiny context-aware INT8 neural model with local n-gram features.

The model selects only from valid character mappings, keeping conversion fast and lightweight without external ML runtimes.

## License

MIT
