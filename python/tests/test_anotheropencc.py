"""Unit tests and throughput benchmark for the anotheropencc Python wrapper."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Allow running directly without pip install
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

import anotheropencc
from anotheropencc import Converter


class TestAnotherOpenCC(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.conv = Converter()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.conv.close()

    def test_s2hk_single(self) -> None:
        cases = [
            ("", ""),
            ("冲唔冲凉", "沖唔沖涼"),
            ("干唔干净", "乾唔乾淨"),
            ("系唔系呀", "係唔係呀"),
            ("佢系咪已经 send 咗 email", "佢係咪已經 send 咗 email"),
            ("我做晒功课喇", "我做晒功課喇"),
            ("余文乐系香港演员", "余文樂係香港演員"),
            ("皇后像后边等", "皇后像後邊等"),
            ("我头发好干", "我頭髮好乾"),
            ("干活很辛苦", "幹活很辛苦"),
        ]
        for src, expected in cases:
            self.assertEqual(self.conv.s2hk(src), expected, f"failed on {src!r}")

    def test_hk2s_single(self) -> None:
        cases = [
            ("", ""),
            ("皇后像後邊等", "皇后像后边等"),
            ("乾隆皇帝去過江南，呢間房好乾淨", "乾隆皇帝去过江南，呢间房好干净"),
            ("我頭髮好乾", "我头发好干"),
            ("一隻手只係得五隻手指", "一只手只系得五只手指"),
        ]
        for src, expected in cases:
            self.assertEqual(self.conv.hk2s(src), expected, f"failed on {src!r}")

    def test_module_helpers(self) -> None:
        self.assertEqual(anotheropencc.s2hk("冲唔冲凉"), "沖唔沖涼")
        self.assertEqual(anotheropencc.hk2s("皇后像後邊等"), "皇后像后边等")
        self.assertEqual(anotheropencc.s2hk_batch(["冲唔冲凉", "干唔干净"]), ["沖唔沖涼", "乾唔乾淨"])
        self.assertEqual(anotheropencc.hk2s_batch(["皇后像後邊等"]), ["皇后像后边等"])

    def test_batch_and_edge_cases(self) -> None:
        self.assertEqual(self.conv.s2hk_batch([]), [])
        self.assertEqual(self.conv.s2hk_batch([""]), [""])
        # Strings containing NUL bytes should fall back cleanly without splitting
        res = self.conv.s2hk_batch(["冲唔冲凉\x00干唔干净", "系唔系呀"])
        self.assertEqual(res, ["沖唔沖涼\x00乾唔乾淨", "係唔係呀"])
        # Multi-chunk batch
        items = ["冲唔冲凉", "干唔干净", "皇后像后边等"] * 5
        self.assertEqual(
            self.conv.s2hk_batch(items, chunk_size=4),
            ["沖唔沖涼", "乾唔乾淨", "皇后像後邊等"] * 5,
        )

    def test_convert_file_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Plain text file
            txt_in = tmp_dir / "in.txt"
            txt_out = tmp_dir / "out.txt"
            txt_in.write_text("冲唔冲凉\n皇后像后边等\n", encoding="utf-8")
            n_lines = self.conv.convert_file(txt_in, txt_out, direction="s2hk")
            self.assertEqual(n_lines, 2)
            self.assertEqual(txt_out.read_text(encoding="utf-8"), "沖唔沖涼\n皇后像後邊等\n")

            # JSONL file with string + list[str] + untouched fields
            jl_in = tmp_dir / "data.jsonl"
            jl_out = tmp_dir / "data_hk.jsonl"
            records = [
                {"id": 1, "text": "冲唔冲凉", "tags": ["干唔干净", "系唔系呀"], "score": 0.9},
                {"id": 2, "text": "皇后像后边等", "tags": None},
            ]
            jl_in.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            n_recs = self.conv.convert_jsonl(jl_in, jl_out, fields=["text", "tags"], direction="s2hk")
            self.assertEqual(n_recs, 2)
            out_recs = [json.loads(l) for l in jl_out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(out_recs[0]["text"], "沖唔沖涼")
            self.assertEqual(out_recs[0]["tags"], ["乾唔乾淨", "係唔係呀"])
            self.assertEqual(out_recs[0]["score"], 0.9)
            self.assertEqual(out_recs[1]["text"], "皇后像後邊等")
            self.assertIsNone(out_recs[1]["tags"])

    def test_large_input_buffer_grow(self) -> None:
        big = "皇后像后边等。" * 2000
        self.assertEqual(self.conv.s2hk(big), "皇后像後邊等。" * 2000)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestAnotherOpenCC)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)

    # Quick throughput benchmark if bench_raptor.txt exists
    bench_file = REPO_ROOT / "eval" / "bench_raptor.txt"
    if bench_file.is_file():
        lines = bench_file.read_text(encoding="utf-8").splitlines()
        total_chars = sum(len(l) for l in lines)
        with Converter() as conv:
            # Warmup
            conv.s2hk_batch(lines[:100])
            rounds = 20
            t0 = time.perf_counter()
            for _ in range(rounds):
                out = conv.s2hk_batch(lines)
            dt = time.perf_counter() - t0
            print(
                f"\nPython s2hk_batch: {len(lines)} sents ({total_chars} chars) x{rounds} | "
                f"{total_chars * rounds / dt / 1e6:.1f}M chars/s"
            )
            t0 = time.perf_counter()
            for _ in range(rounds):
                out_h = conv.hk2s_batch(out)
            dt = time.perf_counter() - t0
            print(
                f"Python hk2s_batch: {len(lines)} sents ({total_chars} chars) x{rounds} | "
                f"{total_chars * rounds / dt / 1e6:.1f}M chars/s"
            )
