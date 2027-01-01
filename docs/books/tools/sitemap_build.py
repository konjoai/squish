"""Write docs/sitemap.xml and docs/robots.txt for squish.run.
Lists every indexable page under docs/books (pages with a noindex tag are left out).
Run from the repo root after learn_build.py:  python3 docs/books/tools/sitemap_build.py"""
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2]
SITE = "https://squish.run"
urls = []
for f in sorted((DOCS / "books").rglob("index.html")):
    html = f.read_text(encoding="utf-8")
    if re.search(r'<meta[^>]+name="robots"[^>]+noindex', html):
        continue
    rel = f.parent.relative_to(DOCS).as_posix()
    img = re.search(r'<meta property="og:image" content="([^"]+)"', html)
    urls.append((f"{SITE}/{rel}/", img.group(1) if img else None))
out = ['<?xml version="1.0" encoding="UTF-8"?>',
       '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">']
for u, img in urls:
    out.append(f"<url><loc>{u}</loc>" + (f"<image:image><image:loc>{img}</image:loc></image:image>" if img else "") + "</url>")
out.append("</urlset>")
(DOCS / "sitemap.xml").write_text("\n".join(out) + "\n", encoding="utf-8")
(DOCS / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}/sitemap.xml\n", encoding="utf-8")
print(len(urls), "urls")
