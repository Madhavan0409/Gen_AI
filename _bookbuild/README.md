# Book build pipeline

Generates `E:\GenAI\GenAI_Master_Textbook.pdf` from the Markdown chapters in `content/`.

## Files

| File | Role |
|---|---|
| `content/*.md` | One file per chapter, sorted by filename (`00` front matter, `01`–`23` chapters, `90`–`94` appendices) |
| `style.css` | A4 print stylesheet: cover, headings, code, tables, callouts, two-column TOC |
| `build.py` | Markdown → `book.html`. Injects invisible `@@Hnn@@` markers next to every heading so page numbers can be recovered |
| `print.mjs` | Headless Edge over the DevTools protocol: prints `dist/cover.pdf` (no header/footer) and `dist/body.pdf` (running header + `page / total`) |
| `assemble.py` | Merges the two PDFs, sets metadata, scans markers into `pages.json`, checks page-number stability |
| `pages.json` | Heading index → page number, produced by pass 1 |

## Rebuild

```powershell
cd E:\GenAI\gen-ai-work-master\_bookbuild

# Pass 1: blank TOC numbers, discover page numbers
python build.py
node print.mjs book.html dist 9333
python assemble.py dist pass1.pdf --pages pages.json

# Pass 2: fill TOC numbers (layout is reserved, so pages do not shift)
python build.py --pages pages.json
node print.mjs book.html dist 9334
python assemble.py dist final.pdf --check pages.json

Copy-Item final.pdf E:\GenAI\GenAI_Master_Textbook.pdf -Force
```

`assemble.py` prints `Page numbers stable across passes` when the two runs agree. If it reports drift, rerun both passes.

## Requirements

- Python 3.11+ with `markdown`, `pygments`, `pypdf` (`pip install markdown pygments pypdf`)
- Node 22+ (global `fetch` and `WebSocket`)
- Microsoft Edge at `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`
  (override with `EDGE_PATH`)

## Notes

- TOC numbers come from markers, so they are real PDF pages, not estimates.
- `pmark` text is white and 1 px; it is invisible in print but present in text extraction.
- The cover is printed separately so it has no header or footer, then merged as page 1.
- Do not commit `.pdf` build artifacts or the `dist/` directory unless asked.
