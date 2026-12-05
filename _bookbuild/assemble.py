"""Merge cover.pdf + body.pdf, then recover the page number of every heading.

Usage:
    python assemble.py dist book.pdf --pages pages.json

The invisible @@Hnn@@ markers inserted by build.py survive as (white) text in
the PDF, so we can map heading index -> PDF page number without guessing.
"""

from argparse import ArgumentParser
from pathlib import Path
import json
import re

from pypdf import PdfReader, PdfWriter

MARKER = re.compile(r"@@H(\d+)@@")


def merge(dist: Path, out: Path) -> int:
    writer = PdfWriter()
    pages = 0
    for name in ("cover.pdf", "body.pdf"):
        reader = PdfReader(str(dist / name))
        for page in reader.pages:
            writer.add_page(page)
            pages += 1
    writer.add_metadata({
        "/Title": "Generative AI: From Notebooks to Systems",
        "/Author": "Compiled from gen-ai-work-master",
        "/Subject": ("A practical GenAI textbook: text normalization, embeddings, RAG, "
                     "LCEL, agents, LangGraph, MCP, and production concerns"),
        "/Keywords": ("GenAI, LLM, RAG, embeddings, FAISS, LangChain, LCEL, agents, "
                      "LangGraph, MCP, Ollama, Pydantic"),
        "/Creator": "headless Edge printToPDF + pypdf",
    })
    with out.open("wb") as handle:
        writer.write(handle)
    return pages


def scan(pdf: Path):
    reader = PdfReader(str(pdf))
    found, duplicates = {}, []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for match in MARKER.finditer(text):
            index = int(match.group(1))
            if index in found and found[index] != number:
                duplicates.append((index, found[index], number))
            found.setdefault(index, number)
    return found, duplicates, len(reader.pages)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("dist", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pages", type=Path, help="write heading -> page map here")
    parser.add_argument("--check", type=Path, help="compare with an existing map")
    args = parser.parse_args()

    total = merge(args.dist, args.out)
    found, duplicates, pages = scan(args.out)

    print(f"Merged {pages} pages -> {args.out} ({args.out.stat().st_size:,} bytes)")
    print(f"Headings located: {len(found)}; duplicate markers: {len(duplicates)}")

    missing = [i for i in range(max(found) + 1) if i not in found] if found else []
    if missing:
        print(f"WARNING: {len(missing)} markers were not found: {missing[:20]}")

    if args.pages:
        payload = {str(k): found[k] for k in sorted(found)}
        args.pages.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote {args.pages}")

    if args.check and args.check.exists():
        previous = json.loads(args.check.read_text(encoding="utf-8"))
        drift = {k: (previous[k], str(found[int(k)])) for k in previous
                 if str(found.get(int(k))) != str(previous[k])}
        if drift:
            print(f"WARNING: {len(drift)} page numbers shifted: {list(drift.items())[:10]}")
        else:
            print("Page numbers stable across passes")


if __name__ == "__main__":
    main()
