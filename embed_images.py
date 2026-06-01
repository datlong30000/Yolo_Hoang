"""Make markdown files self-contained: replace local image links with
base64 data URIs so they render in ANY viewer (no path dependency)."""
import base64, re, sys
from pathlib import Path

MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}
PAT = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')

for md_path in map(Path, sys.argv[1:]):
    base = md_path.parent
    text = md_path.read_text(encoding="utf-8")

    def repl(m):
        alt, src = m.group(1), m.group(2).strip()
        if src.startswith(("http://", "https://", "data:")):
            return m.group(0)
        p = (base / src).resolve()
        if not p.exists():
            print(f"  !! missing: {src}")
            return m.group(0)
        mime = MIME.get(p.suffix.lower())
        if not mime:
            return m.group(0)
        b64 = base64.b64encode(p.read_bytes()).decode()
        print(f"  embedded {src} ({p.stat().st_size//1024} KB)")
        return f"![{alt}](data:{mime};base64,{b64})"

    new = PAT.sub(repl, text)
    md_path.write_text(new, encoding="utf-8")
    print(f"DONE {md_path}  ({len(new)//1024} KB)")
