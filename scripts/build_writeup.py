"""Render docs/writeup.md -> docs/writeup.pdf (A4) with headless Chrome and enforce the 2-page limit.

Usage: python scripts/build_writeup.py   (exits 1 if the PDF exceeds 2 pages)
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
CSS = """
@page { size: A4; margin: 11mm 12mm; }
body { font: 8.6pt/1.32 "Helvetica Neue", Arial, sans-serif; color: #191919; }
h1 { font-size: 13pt; margin: 0 0 3pt; } h2 { font-size: 10pt; margin: 7pt 0 2pt; border-bottom: 1px solid #ddd; }
p { margin: 2pt 0 4pt; } ul { margin: 2pt 0 4pt 14pt; padding: 0; } li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; margin: 3pt 0 5pt; font-size: 8.1pt; }
th, td { border: 1px solid #ddd; padding: 1.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #f3f3f3; } code { font-size: 7.8pt; background: #f3f3f3; padding: 0 2px; }
"""


def gfm_lists_to_python_markdown(md: str) -> str:
    """GitHub renders lists right after a paragraph and 2-space nested items; Python-Markdown needs a blank line
    before a list and 4-space nesting. Normalise so the PDF matches what GitHub shows."""
    out: list[str] = []
    for line in md.splitlines():
        stripped = line.lstrip(" ")
        indent = len(line) - len(stripped)
        is_item = stripped.startswith(("- ", "* ")) or (stripped[:1].isdigit() and stripped[1:3] == ". ")
        if is_item:
            line = " " * (indent * 2) + stripped  # 2-space nesting -> 4-space nesting
            prev = out[-1] if out else ""
            p = prev.lstrip(" ")
            prev_is_item = p.startswith(("- ", "* ")) or (p[:1].isdigit() and p[1:3] == ". ")
            if prev.strip() and not prev_is_item:
                out.append("")
        out.append(line)
    return "\n".join(out)


def main() -> int:
    md = gfm_lists_to_python_markdown((ROOT / "docs" / "writeup.md").read_text())
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>" \
           f"{markdown.markdown(md, extensions=['tables'])}</body></html>"
    out = ROOT / "docs" / "writeup.pdf"
    with tempfile.TemporaryDirectory() as td:
        h = Path(td) / "writeup.html"
        h.write_text(html)
        subprocess.run(["google-chrome", "--headless=new", "--no-pdf-header-footer", f"--user-data-dir={td}/p",
                        f"--print-to-pdf={out}", h.as_uri()], check=True, capture_output=True)
    pages = int(next(line.split()[-1] for line in subprocess.run(["pdfinfo", str(out)], capture_output=True,
                                                                text=True).stdout.splitlines()
                     if line.startswith("Pages:")))
    print(f"{out} : {pages} page(s)")
    return 0 if pages <= 2 else 1


if __name__ == "__main__":
    sys.exit(main())
