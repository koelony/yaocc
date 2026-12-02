"""CLI entrypoint: `python -m anotheropencc` for text and JSONL pre/post-processing."""

from __future__ import annotations

import argparse
import sys

from . import Converter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m anotheropencc",
        description="Fast bidirectional Simplified <-> HK Traditional Chinese converter",
    )
    dir_group = parser.add_mutually_exclusive_group()
    dir_group.add_argument("--s2hk", action="store_true", help="Simplified -> HK Traditional (default)")
    dir_group.add_argument("--hk2s", action="store_true", help="HK Traditional -> Simplified")
    parser.add_argument("--model", default=None, help="Path to .aocc model file")
    parser.add_argument("--lib", default=None, help="Path to libanotheropencc shared library")
    parser.add_argument("-i", "--input", default=None, help="Input file (default: stdin)")
    parser.add_argument("-o", "--output", default=None, help="Output file (default: stdout)")
    parser.add_argument(
        "--jsonl-fields",
        default=None,
        help="Comma-separated JSONL field names to convert (enables JSONL mode)",
    )
    parser.add_argument("--chunk-size", type=int, default=4096, help="Batch chunk size")
    args = parser.parse_args(argv)

    direction = "hk2s" if args.hk2s else "s2hk"

    with Converter(model_path=args.model, lib_path=args.lib) as conv:
        if args.jsonl_fields:
            fields = [f.strip() for f in args.jsonl_fields.split(",") if f.strip()]
            if not args.input or not args.output:
                parser.error("--jsonl-fields requires both -i/--input and -o/--output")
            conv.convert_jsonl(args.input, args.output, fields=fields, direction=direction, chunk_size=args.chunk_size)
            return 0

        if args.input and args.output:
            conv.convert_file(args.input, args.output, direction=direction, chunk_lines=args.chunk_size)
            return 0

        fin = open(args.input, "r", encoding="utf-8") if args.input else sys.stdin
        fout = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
        try:
            lines = (line.rstrip("\r\n") for line in fin)
            for out_line in conv.iter_convert(lines, direction=direction, chunk_size=args.chunk_size):
                fout.write(out_line + "\n")
        finally:
            if args.input:
                fin.close()
            if args.output:
                fout.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
