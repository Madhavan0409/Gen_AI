"""Assemble the GenAI textbook HTML from Markdown chapters.

Usage:
    python build.py                      # pass 1: TOC page numbers blank
    python build.py --pages pages.json   # pass 2: fill page numbers

Output: book.html  (printed to PDF by print.mjs)
"""

from argparse import ArgumentParser
from pathlib import Path
import datetime
import html
import json
import re

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "content"
OUT = ROOT / "book.html"
TITLE = "Generative AI: From Notebooks to Systems"
SUBTITLE = ("A practical textbook built from a real GenAI learning repository - "
            "text normalization, embeddings, RAG, LCEL, agents, LangGraph, MCP, and production concerns.")

HEADING_RE = re.compile(r"(<h([12])\b[^>]*>)(.*?)(</h\2>)", re.S)
INLINE_CODE_RE = re.compile(r"`([^`]*)`")
EMPHASIS_RE = re.compile(r"(\*\*|__|\*|_)")


def chapters():
    files = sorted(CONTENT.glob("*.md"))
    if not files:
        raise SystemExit("No chapter files found in content/")
    return files


def headings(path: Path):
    """Collect (level, text) for h1/h2 outside code fences, in document order."""
    out, in_fence = [], False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("## "):
            out.append((2, line[3:].strip()))
        elif line.startswith("# "):
            out.append((1, line[2:].strip()))
    return out


def build_plan(files):
    """Assign one global index to every heading, in render order."""
    plan, index = [], 0
    for f in files:
        for level, text in headings(f):
            plan.append({"file": f, "level": level, "text": text, "index": index})
            index += 1
    return plan


def plain(text: str) -> str:
    """Strip the small amount of Markdown that appears inside headings."""
    text = INLINE_CODE_RE.sub(r"\1", text)
    text = EMPHASIS_RE.sub("", text)
    return text.strip()


def inject_markers(rendered: str, entries) -> str:
    """Add an invisible page marker inside each h1/h2 so the PDF can be indexed."""
    it = iter(entries)

    def repl(match):
        entry = next(it)  # raises if HTML and plan disagree
        # Marker sits *after* the heading so PDF bookmarks stay clean.
        return (f'{match.group(0)}'
                f'<span class="pmark">@@H{entry["index"]}@@</span>')

    return HEADING_RE.sub(repl, rendered)


def toc_html(plan, page_map):
    """Build a two-column contents page with real page numbers."""
    groups, current = [], None
    for entry in plan:
        if entry["level"] == 1:
            current = {"entry": entry, "sections": []}
            groups.append(current)
        elif current is not None:
            current["sections"].append(entry)
        else:
            current = {"entry": entry, "sections": []}
            groups.append(current)

    def page(entry):
        value = page_map.get(str(entry["index"]))
        return str(value) if value else "&nbsp;"

    blocks = []
    for group in groups:
        entry = group["entry"]
        blocks.append('<div class="toc-group">')
        blocks.append(
            f'<div class="toc-chapter"><span class="toc-page">{page(entry)}</span>'
            f'{html.escape(plain(entry["text"]))}</div>'
        )
        for section in group["sections"]:
            blocks.append(
                f'<div class="toc-section"><span class="toc-page">{page(section)}</span>'
                f'{html.escape(plain(section["text"]))}</div>'
            )
        blocks.append("</div>")

    return (
        '<nav class="toc"><h1>Contents</h1>'
        '<div class="toc-cols">'
        + "\n".join(blocks)
        + "</div></nav>"
    )


def render_body():
    md = markdown.Markdown(
        extensions=[
            "extra",          # tables, fenced_code, attr_list, def_list, footnotes
            "sane_lists",
            "toc",
            "codehilite",
            "admonition",
        ],
        extension_configs={
            "toc": {"toc_depth": "2-3", "permalink": False},
            "codehilite": {"guess_lang": False, "css_class": "codehilite", "linenums": False},
        },
        output_format="html5",
    )
    files = chapters()
    plan = build_plan(files)
    by_file = {f: [e for e in plan if e["file"] == f] for f in files}

    parts = []
    for f in files:
        rendered = md.convert(f.read_text(encoding="utf-8"))
        rendered = inject_markers(rendered, by_file[f])
        md.reset()
        parts.append(f'<section class="chapter" id="{f.stem}">')
        parts.append(rendered)
        parts.append("</section>")
    return "\n".join(parts), plan


def template(body: str, pygments_css: str) -> str:
    today = datetime.date.today().strftime("%d %B %Y")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(TITLE)}</title>
<meta name="author" content="Compiled from gen-ai-work-master">
<meta name="description" content="Practical Generative AI textbook">
<style>
{pygments_css}
</style>
<link rel="stylesheet" href="style.css">
</head>
<body>

<section class="cover">
  <div class="band">
    <div class="kicker">Master Notebook &amp; Textbook</div>
    <h1 class="title">Generative AI<br>From Notebooks to Systems</h1>
    <p class="subtitle">{html.escape(SUBTITLE)}</p>
  </div>
  <div class="cover-pills">
    <span class="pill">LLM APIs</span>
    <span class="pill">Text Normalization</span>
    <span class="pill">Chunking</span>
    <span class="pill">Embeddings</span>
    <span class="pill">FAISS</span>
    <span class="pill">RAG</span>
    <span class="pill">Retrieval Metrics</span>
    <span class="pill">LCEL</span>
    <span class="pill">Pydantic</span>
    <span class="pill">Memory</span>
    <span class="pill">Agents</span>
    <span class="pill">LangGraph</span>
    <span class="pill">Ollama</span>
    <span class="pill">MCP</span>
  </div>
  <div class="meta">
    <div><strong>Source repository:</strong> E:\\GenAI\\gen-ai-work-master</div>
    <div><strong>Scope:</strong> 23 chapters, 5 appendices, every concept demonstrated in the repo</div>
    <div><strong>Compiled:</strong> {today}</div>
    <div><strong>Level:</strong> Python-literate beginner to working practitioner</div>
  </div>
</section>

<main class="content">
{body}
</main>
</body>
</html>
"""


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--pages", type=Path, help="JSON map of heading index to page number")
    args = parser.parse_args()

    page_map = json.loads(args.pages.read_text(encoding="utf-8")) if args.pages else {}
    body, plan = render_body()
    contents = toc_html(plan, page_map)
    pygments_css = HtmlFormatter(style="friendly").get_style_defs(".codehilite")
    OUT.write_text(template(contents + body, pygments_css), encoding="utf-8")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(plan)} headings, "
          f"{len(page_map)} page numbers)")


if __name__ == "__main__":
    main()
