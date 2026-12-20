"""CLI: search a folder of text files with BM25."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .index import BM25Index

SUFFIXES = {".txt", ".md", ".rst"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bm25", description="بحث BM25 في فولدر")
    parser.add_argument("folder")
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    args = parser.parse_args(argv)

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"مش فولدر: {folder}", file=sys.stderr)
        return 2
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in SUFFIXES)
    if not files:
        print("مفيش ملفات نصية.", file=sys.stderr)
        return 2

    index = BM25Index(k1=args.k1, b=args.b)
    for path in files:
        index.add(f"{path.name}: {path.read_text(encoding='utf-8', errors='replace')}")
    results = index.search(args.query, limit=args.limit)
    if not results:
        print("مفيش نتايج.")
        return 1
    for doc_id, score, text in results:
        print(f"[{score:.3f}] {text[:160]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
