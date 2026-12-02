"""Zero-dependency Python wrapper for `anotheropencc` (Rust `cdylib` via `ctypes`).

Designed for high-throughput data pre- and post-processing (LLM/ASR datasets,
JSONL corpora, subtitles, and streaming text pipelines).
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Literal, Optional, Sequence, Union

Direction = Literal["s2hk", "hk2s"]
PathLike = Union[str, os.PathLike]

_DIR_MAP = {"s2hk": 0, "hk2s": 1}


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libanotheropencc.dylib"
    if sys.platform == "win32":
        return "anotheropencc.dll"
    return "libanotheropencc.so"


def _find_library(lib_path: Optional[PathLike] = None) -> Path:
    if lib_path is not None:
        p = Path(lib_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"anotheropencc shared library not found at: {p}")

    env_path = os.environ.get("AOCC_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"AOCC_LIB_PATH does not exist: {p}")

    fname = _lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / fname,
        repo_root / "rust" / "target" / "release" / fname,
        repo_root / "rust" / "target" / "debug" / fname,
    ]
    for c in candidates:
        if c.is_file():
            return c

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate {fname}. Build it first with:\n"
        f"  cd rust && RUSTFLAGS='-C target-cpu=native' cargo build --release\n"
        f"Searched:\n  {searched}"
    )


def _find_model(model_path: Optional[PathLike] = None) -> Path:
    if model_path is not None:
        p = Path(model_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"AOCC model not found at: {p}")

    env_path = os.environ.get("AOCC_MODEL_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"AOCC_MODEL_PATH does not exist: {p}")

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / "anotheropencc.aocc",
        repo_root / "models" / "anotheropencc.aocc",
    ]
    for c in candidates:
        if c.is_file():
            return c

    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate anotheropencc.aocc. Pass model_path=... or set AOCC_MODEL_PATH.\n"
        f"Searched:\n  {searched}"
    )


def _load_cdll(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))

    lib.aocc_open.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.aocc_open.restype = ctypes.c_void_p

    lib.aocc_close.argtypes = [ctypes.c_void_p]
    lib.aocc_close.restype = None

    lib.aocc_convert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.aocc_convert.restype = ctypes.c_int32

    lib.aocc_convert_delimited.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.aocc_convert_delimited.restype = ctypes.c_int32

    lib.aocc_free_buf.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.aocc_free_buf.restype = None

    return lib


class Converter:
    """Thread-safe, mmap-backed bidirectional Simplified <-> HK Traditional converter.

    Example:
        >>> conv = Converter()
        >>> conv.s2hk("冲唔冲凉")
        '沖唔沖涼'
        >>> conv.hk2s("皇后像後邊等")
        '皇后像后边等'
        >>> conv.s2hk_batch(["冲唔冲凉", "干唔干净"])
        ['沖唔沖涼', '乾唔乾淨']
    """

    def __init__(
        self,
        model_path: Optional[PathLike] = None,
        lib_path: Optional[PathLike] = None,
    ) -> None:
        self._lib_path = _find_library(lib_path)
        self._model_path = _find_model(model_path)
        self._lib = _load_cdll(self._lib_path)

        path_bytes = os.fsencode(self._model_path)
        handle = self._lib.aocc_open(path_bytes, len(path_bytes))
        if not handle:
            raise RuntimeError(f"Failed to load AOCC model: {self._model_path}")
        self._handle: Optional[int] = handle
        self._lock = threading.Lock()
        self._buf = ctypes.create_string_buffer(4096)

    def close(self) -> None:
        """Release the underlying mmap handle."""
        if self._handle:
            self._lib.aocc_close(self._handle)
            self._handle = None

    def __enter__(self) -> "Converter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("Converter is closed")
        return self._handle

    @staticmethod
    def _parse_dir(direction: Direction) -> int:
        d = _DIR_MAP.get(direction)
        if d is None:
            raise ValueError(f"Invalid direction {direction!r}; expected 's2hk' or 'hk2s'")
        return d

    # ── Single-string API ────────────────────────────────────────────────────

    def convert(self, text: str, direction: Direction = "s2hk") -> str:
        """Convert a single string in the given direction ('s2hk' or 'hk2s')."""
        if not text:
            return ""
        handle = self._require_handle()
        dir_id = self._parse_dir(direction)
        data = text.encode("utf-8")
        in_len = len(data)
        out_len = ctypes.c_size_t(0)

        with self._lock:
            need = max(4096, in_len * 2 + 16)
            if len(self._buf) < need:
                self._buf = ctypes.create_string_buffer(need)

            rc = self._lib.aocc_convert(
                handle, dir_id, data, in_len, self._buf, len(self._buf), ctypes.byref(out_len)
            )
            if rc == 1:
                self._buf = ctypes.create_string_buffer(out_len.value + 64)
                rc = self._lib.aocc_convert(
                    handle, dir_id, data, in_len, self._buf, len(self._buf), ctypes.byref(out_len)
                )
            if rc != 0:
                raise RuntimeError(f"aocc_convert failed with code {rc}")
            return self._buf.raw[: out_len.value].decode("utf-8")

    def s2hk(self, text: str) -> str:
        """Convert Simplified Chinese to Hong Kong Traditional Chinese."""
        return self.convert(text, "s2hk")

    def hk2s(self, text: str) -> str:
        """Convert Hong Kong Traditional Chinese to Simplified Chinese."""
        return self.convert(text, "hk2s")

    # ── High-throughput Batch & Streaming API (Data Pre/Post-Processing) ─────

    def _convert_chunk_ffi(self, chunk: Sequence[str], dir_id: int) -> List[str]:
        if not chunk:
            return []
        # Fast path: join with NUL byte and convert the entire chunk in one Rust FFI call.
        # Fall back to per-item conversion only if a string literally contains NUL.
        if any("\x00" in s for s in chunk):
            direction: Direction = "s2hk" if dir_id == 0 else "hk2s"
            return [self.convert(s, direction) for s in chunk]

        handle = self._require_handle()
        payload = "\x00".join(chunk).encode("utf-8")
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t(0)
        rc = self._lib.aocc_convert_delimited(
            handle, dir_id, 0, payload, len(payload), ctypes.byref(out_ptr), ctypes.byref(out_len)
        )
        if rc != 0:
            raise RuntimeError(f"aocc_convert_delimited failed with code {rc}")
        try:
            raw = ctypes.string_at(out_ptr.value, out_len.value) if out_len.value else b""
        finally:
            if out_ptr.value:
                self._lib.aocc_free_buf(out_ptr, out_len)
        return raw.decode("utf-8").split("\x00")

    def iter_convert(
        self,
        texts: Iterable[str],
        direction: Direction = "s2hk",
        chunk_size: int = 4096,
    ) -> Iterator[str]:
        """Stream-convert an iterable of strings in batches (low memory, native Rust speed)."""
        dir_id = self._parse_dir(direction)
        buf: List[str] = []
        for t in texts:
            buf.append(t)
            if len(buf) >= chunk_size:
                yield from self._convert_chunk_ffi(buf, dir_id)
                buf.clear()
        if buf:
            yield from self._convert_chunk_ffi(buf, dir_id)

    def convert_batch(
        self,
        texts: Iterable[str],
        direction: Direction = "s2hk",
        chunk_size: int = 4096,
    ) -> List[str]:
        """Convert a batch/iterable of strings into a list at full native Rust throughput."""
        return list(self.iter_convert(texts, direction=direction, chunk_size=chunk_size))

    def s2hk_batch(self, texts: Iterable[str], chunk_size: int = 4096) -> List[str]:
        """Batch-convert Simplified Chinese strings to Hong Kong Traditional Chinese."""
        return self.convert_batch(texts, direction="s2hk", chunk_size=chunk_size)

    def hk2s_batch(self, texts: Iterable[str], chunk_size: int = 4096) -> List[str]:
        """Batch-convert Hong Kong Traditional Chinese strings to Simplified Chinese."""
        return self.convert_batch(texts, direction="hk2s", chunk_size=chunk_size)

    def convert_file(
        self,
        in_path: PathLike,
        out_path: PathLike,
        direction: Direction = "s2hk",
        chunk_lines: int = 4096,
        encoding: str = "utf-8",
    ) -> int:
        """Stream-convert a line-oriented text file (`.txt`, `.srt`, etc.). Returns line count."""
        dir_id = self._parse_dir(direction)
        count = 0
        with open(in_path, "r", encoding=encoding) as fin, open(
            out_path, "w", encoding=encoding
        ) as fout:
            chunk: List[str] = []
            for line in fin:
                chunk.append(line.rstrip("\r\n"))
                if len(chunk) >= chunk_lines:
                    converted = self._convert_chunk_ffi(chunk, dir_id)
                    fout.write("\n".join(converted) + "\n")
                    count += len(converted)
                    chunk.clear()
            if chunk:
                converted = self._convert_chunk_ffi(chunk, dir_id)
                fout.write("\n".join(converted) + "\n")
                count += len(converted)
        return count

    def iter_convert_records(
        self,
        records: Iterable[Dict[str, Any]],
        fields: Sequence[str],
        direction: Direction = "s2hk",
        chunk_size: int = 4096,
        in_place: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        """Stream-convert specified string (or list[str]) fields in dict records.

        Ideal for HuggingFace Datasets, JSONL pre-processing, and LLM/ASR post-processing.
        """
        dir_id = self._parse_dir(direction)
        field_list = list(fields)
        rec_buf: List[Dict[str, Any]] = []

        def flush(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            flat_texts: List[str] = []
            # Track (record_idx, field_name, list_idx_or_None)
            slots: List[tuple[int, str, Optional[int]]] = []
            out_batch = batch if in_place else [dict(r) for r in batch]
            for r_i, rec in enumerate(out_batch):
                for f in field_list:
                    val = rec.get(f)
                    if isinstance(val, str):
                        slots.append((r_i, f, None))
                        flat_texts.append(val)
                    elif isinstance(val, list):
                        new_list = list(val)
                        rec[f] = new_list
                        for l_i, item in enumerate(new_list):
                            if isinstance(item, str):
                                slots.append((r_i, f, l_i))
                                flat_texts.append(item)
            if flat_texts:
                converted = self._convert_chunk_ffi(flat_texts, dir_id)
                for (r_i, f, l_i), text in zip(slots, converted):
                    if l_i is None:
                        out_batch[r_i][f] = text
                    else:
                        out_batch[r_i][f][l_i] = text
            return out_batch

        for rec in records:
            rec_buf.append(rec)
            if len(rec_buf) >= chunk_size:
                yield from flush(rec_buf)
                rec_buf.clear()
        if rec_buf:
            yield from flush(rec_buf)

    def convert_jsonl(
        self,
        in_path: PathLike,
        out_path: PathLike,
        fields: Sequence[str],
        direction: Direction = "s2hk",
        chunk_size: int = 4096,
        encoding: str = "utf-8",
    ) -> int:
        """Stream-convert specified fields of a `.jsonl` dataset file. Returns record count."""
        count = 0

        def _read_jsonl() -> Iterator[Dict[str, Any]]:
            with open(in_path, "r", encoding=encoding) as fin:
                for line in fin:
                    s = line.strip()
                    if s:
                        yield json.loads(s)

        with open(out_path, "w", encoding=encoding) as fout:
            for rec in self.iter_convert_records(
                _read_jsonl(), fields=fields, direction=direction, chunk_size=chunk_size, in_place=True
            ):
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        return count


# ── Lazy module-level singleton helpers ──────────────────────────────────────

_default_lock = threading.Lock()
_default_converter: Optional[Converter] = None


def _get_default() -> Converter:
    global _default_converter
    if _default_converter is None:
        with _default_lock:
            if _default_converter is None:
                _default_converter = Converter()
    return _default_converter


def s2hk(text: str) -> str:
    return _get_default().s2hk(text)


def hk2s(text: str) -> str:
    return _get_default().hk2s(text)


def s2hk_batch(texts: Iterable[str], chunk_size: int = 4096) -> List[str]:
    return _get_default().s2hk_batch(texts, chunk_size=chunk_size)


def hk2s_batch(texts: Iterable[str], chunk_size: int = 4096) -> List[str]:
    return _get_default().hk2s_batch(texts, chunk_size=chunk_size)


__all__ = [
    "Converter",
    "Direction",
    "s2hk",
    "hk2s",
    "s2hk_batch",
    "hk2s_batch",
]
