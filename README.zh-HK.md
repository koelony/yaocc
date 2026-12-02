# anotheropencc

[English](README.md) | **繁體中文（香港）**

**唔好再將啱嘅廣東話轉錯做錯嘅繁體字。**

**最快、最準確**嘅純 Rust & TypeScript **雙向** 簡體 ⇄ 繁體中文（香港／廣東話）轉換器——零外部依賴，單一 2.18 MB `mmap` 神經網絡模型同時支援 `s2hk` 同 `hk2s`。

**[免費網上轉換工具 →](https://ming030890.github.io/anotheropencc/)** — 100% 瀏覽器本地運行，支援 `.txt`／`.srt`，唔會上傳文字。

---

## 點解要多個轉換器？

日常生活中見過太多轉錯嘅中文字，特別係廣東話語音輸入同 AI 生成文字，好多都係源自現有嘅簡繁轉換器。

簡繁轉換唔只係逐字替換——揀邊隻字要睇上下文，尤其係日常香港廣東話。

例如 OpenCC 會將好自然嘅 `冲唔冲凉` 轉成 `衝唔沖涼`，或者將 `干唔干净` 轉成 `幹唔乾淨`。

我寫 `anotheropencc` 就係為咗解決呢啲錯字，同時保持極快速度，唔使搬個大型語言模型出嚟。

## 點解用佢？

- **最準確：** 廣東話口語評測集多義字準確率 98.5%（Macro-F1 88.1%），最小對照集 **Macro-F1 達 94.1%**——大幅領先 OpenCC、`zhconv-rs` 同 繁化姬（Fanhuaji）。
- **專注香港用法：** 處理日常廣東話、人名同中英夾雜文本，並支援雙向 `hk2s`。
- **最快最輕：** **峰值記憶體僅 2.98 MB**（比 `zhconv-rs` 少 2.7 倍、比 OpenCC 少 14.6 倍）、`s2hk` **39.8M 字/秒**、`hk2s` **155.1M 字/秒**（比 `zhconv-rs` 快 4.6 倍）、冷啟動 **< 0.1 ms**（比 `zhconv-rs` 快 97 倍）——而且係真正嘅神經網絡推論。
- **易於整合：** 零外部依賴（0 個 crate vs `zhconv-rs` 59 個）、純 Rust & TypeScript、支援 `mmap`。

## 例子

| 輸入 | OpenCC `s2hk` | `anotheropencc` |
|---|---|---|
| `冲唔冲凉` | `衝唔沖涼` ❌ | **`沖唔沖涼`** ✅ |
| `干唔干净` | `幹唔乾淨` ❌ | **`乾唔乾淨`** ✅ |
| `系唔系呀` | `系唔系呀` ❌ | **`係唔係呀`** ✅ |
| `佢系咪已经 send 咗 email` | `佢系咪已經 send 咗 email` ❌ | **`佢係咪已經 send 咗 email`** ✅ |
| `我做晒功课喇` | `我做曬功課喇` ❌ | **`我做晒功課喇`** ✅ |
| `余文乐系香港演员` | `余文樂系香港演員` ❌ | **`余文樂係香港演員`** ✅ |

## 評測結果

### 準確率 — 多義字準確率 / Macro-F1

| 轉換器 | 精選最小對照集 (95) | Common Voice `yue` (1,206) | 廣東話口語集 (2k) |
|---|---:|---:|---:|
| `zhconv` / `zhconv-rs` | 70.8% / 66.3% | 65.3% / 58.1% | 73.1% / 64.4% |
| `OpenCC` | 74.8% / 71.7% | 68.7% / 69.6% | 74.3% / 66.5% |
| `Fanhuaji` | 85.0% / 88.5% | 70.2% / 68.0% | 76.6% / 70.9% |
| **`anotheropencc`** | **94.6% / 94.1%** | **98.8% / 83.8%** | **98.5% / 88.1%** |

### 速度與記憶體 — Apple Silicon，單線程

| 轉換器 | 峰值記憶體 | 吞吐量 | 冷啟動 | 依賴數 |
|---|---:|---:|---:|---:|
| OpenCC 1.4.2 (C++) | 43.6 MB | 0.71M 字/秒 | ~40 ms | C++ / marisa |
| `zhconv` (Python) | 43.0 MB | 3.58M 字/秒 | ~15 ms | Python |
| `zhconv-rs` (Rust) | 8.11 MB | 33.4M 字/秒 | 8.76 ms | 59 crates |
| **`anotheropencc` (`s2hk`)** | **2.98 MB** | **39.8M 字/秒** | **0.09 ms** | **0 crates** |
| **`anotheropencc` (`hk2s`)** | **2.09 MB** | **155.1M 字/秒** | **0.05 ms** | **0 crates** |

## 快速開始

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

**Python**（透過 `ctypes` 零依賴調用，批次吞吐量達 `20.8M 字/秒` `s2hk`／`40.9M 字/秒` `hk2s`，見 [`python/`](python/)）：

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

**TypeScript / JavaScript**（支援 Node.js、Bun、Deno 同瀏覽器，零依賴，見 [`ts/`](ts/)）：

```ts
import fs from "node:fs";
import { AoccConverter } from "./ts/src/index.ts";

const conv = AoccConverter.fromBytes(fs.readFileSync("models/anotheropencc.aocc"));
console.log(conv.s2hk("冲唔冲凉")); // 沖唔沖涼
console.log(conv.hk2s("乾隆皇帝去過江南，呢間房好乾淨")); // 乾隆皇帝去过江南，呢间房好干净
```

## 原理

無歧義字符直接用 $O(1)$ 查表；只喺約 259 個多義字先會用到超輕量 INT8 語境神經模型配局部 n-gram 特徵。

模型只會喺合法候選字入面揀，保持極快、極輕量，而且唔需要任何外部 ML 推論引擎。

## 授權條款

MIT
