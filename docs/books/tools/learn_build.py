"""Build the Parents' Corner pages (squish.run/books/learn/) from learn_content.py.

Run from the repo root:  python3 docs/books/tools/learn_build.py
Writes docs/books/learn/**/index.html and docs/books/printables/index.html.
"""

import html
import json
import re
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from learn_content import ARTICLES, BOOKS, PILLARS, PRINTABLES  # noqa: E402

BOOKS_DIR = HERE.parent
SITE = "https://squish.run/books"
BUILD_DATE = "2027-01-01"


def esc(text):
    # Typographic apostrophes in visible text (matches the home page). No source URL contains one.
    return html.escape(text.replace("'", "\u2019"), quote=True)


def inline(text):
    """Escape text, then turn [label](url) into links."""
    out, rest = [], text
    while "[" in rest and "](" in rest:
        start = rest.index("[")
        mid = rest.find("](", start)
        end = rest.find(")", mid)
        if mid == -1 or end == -1:
            break
        out.append(esc(rest[:start]))
        label, url = rest[start + 1 : mid], rest[mid + 2 : end]
        ext = url.startswith("http") and "squish.run" not in url
        attrs = ' target="_blank" rel="noopener"' if ext else ""
        out.append(f'<a href="{esc(url)}"{attrs}>{esc(label)}</a>')
        rest = rest[end + 1 :]
    out.append(esc(rest))
    return "".join(out)


CSS = """
*{box-sizing:border-box}
body{margin:0;font-family:'Nunito',sans-serif;color:#3B2352;line-height:1.65;font-size:17px;background:#FFFBF4}
a{color:#5A2794;font-weight:700}
a:focus-visible,button:focus-visible{outline:3px solid #5A2794;outline-offset:3px}
.skip{position:absolute;left:-9999px}.skip:focus{left:12px;top:12px;background:#fff;padding:8px 12px;border-radius:8px;z-index:9}
.top{background:linear-gradient(135deg,#FFF3D6 0%,#F3E6FF 55%,#E0F0FF 100%);border-bottom:3px solid #E6D6FA}
.top-in{max-width:960px;margin:0 auto;padding:14px 20px;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;text-decoration:none;color:#4B2D6F;font-family:'Baloo 2',sans-serif;font-weight:800;font-size:18px}
.brand img{width:36px;height:36px;object-fit:contain}
.top nav{display:flex;gap:16px;flex-wrap:wrap}
.top nav a{text-decoration:none;font-weight:800;font-size:15px;padding:6px 2px}
main{max-width:760px;margin:0 auto;padding:22px 20px 40px}
main.wide{max-width:960px}
.crumbs{font-size:14px;font-weight:700;color:#6B5580;margin:0 0 10px}
.crumbs a{text-decoration:none}
h1{font-family:'Baloo 2',sans-serif;font-weight:800;font-size:clamp(30px,5.5vw,42px);line-height:1.1;color:#39205C;margin:0 0 14px}
h2{font-family:'Baloo 2',sans-serif;font-weight:800;font-size:25px;line-height:1.2;color:#39205C;margin:30px 0 10px}
h3{font-family:'Baloo 2',sans-serif;font-weight:800;font-size:20px;color:#39205C;margin:0 0 6px}
.lead{font-size:19px;color:#4B2D6F;margin:0 0 18px}
.answer{background:#FFF3D6;border:3px solid #FFD34D;border-radius:18px;padding:14px 18px;margin:0 0 20px;font-weight:700}
.answer strong{display:block;font-family:'Baloo 2',sans-serif;font-size:18px;color:#3B1F5C}
.moment{border-left:5px solid #8B5FBF;background:#F3ECFA;padding:12px 16px;margin:0 0 18px;border-radius:0 14px 14px 0;font-style:italic}
ol.steps,ul.points{padding-left:24px;margin:0 0 12px}
ol.steps li,ul.points li{margin:0 0 8px}
.tonight{background:#E0F0FF;border-radius:18px;padding:14px 18px;margin:22px 0}
.tonight strong{font-family:'Baloo 2',sans-serif;font-size:18px;color:#1F3A5C;display:block}
.why ul{padding-left:22px}.why li{margin:0 0 8px}
.medical{font-size:15px;color:#6B5580;font-weight:700}
.boxes{display:grid;gap:16px;margin:28px 0 8px}
.box{background:#fff;border:3px solid #E6D6FA;border-radius:22px;padding:16px 18px;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.box img{width:96px;height:96px;border-radius:12px;object-fit:cover;flex:none}
.box .txt{flex:1;min-width:200px}
.box p{margin:2px 0 8px}
.btn{display:inline-block;font-family:'Baloo 2',sans-serif;font-weight:800;font-size:17px;color:#3B1F5C;background:#FFD34D;text-decoration:none;padding:10px 18px;border-radius:14px;box-shadow:0 5px 0 #E0AB00;min-height:44px}
.btn.alt{background:#EBDDFB;box-shadow:0 5px 0 #C9B0EC}
.kicker{font-size:13px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;color:#8B5FBF;margin:0}
.related{margin-top:28px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:16px;margin:12px 0 0}
.card{display:block;background:#fff;border:3px solid #E6D6FA;border-radius:20px;padding:16px 18px;text-decoration:none;color:#3B2352}
.card:hover{border-color:#8B5FBF}
.card h3,.card h2{margin:0 0 4px;font-size:20px}
.card p{margin:0;font-weight:600;font-size:15px;color:#6B5580}
.card img{display:block;width:calc(100% + 36px);height:auto;aspect-ratio:1200/630;margin:-16px -18px 12px;border-radius:17px 17px 0 0}
.hero{margin:6px 0 18px}
.hero img{display:block;width:100%;height:auto;aspect-ratio:1200/630;border-radius:22px;box-shadow:0 6px 18px rgba(59,31,92,.14)}
.card .count{display:inline-block;margin-top:8px;font-size:13px;font-weight:800;color:#5A2794}
.soon{color:#6B5580;font-weight:700}
footer{text-align:center;padding:22px 16px 34px;font-size:14px;color:#6B5580;border-top:2px dashed #E6D6FA}
footer a{font-weight:800}
@media (prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
"""


def head(title, desc, path, og_image="assets/og-image.jpg", og_alt="Squish and Lilyan from the Learning with Squish books."):
    url = f"{SITE}/{path}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{esc(title)} | Learning with Squish</title>
<meta name="description" content="{esc(desc)}" />
<link rel="canonical" href="{url}" />
<meta property="og:type" content="article" />
<meta property="og:title" content="{esc(title)}" />
<meta property="og:description" content="{esc(desc)}" />
<meta property="og:url" content="{url}" />
<meta property="og:image" content="{SITE}/{og_image}" />
<meta property="og:image:width" content="1200" />
<meta property="og:image:height" content="630" />
<meta property="og:image:alt" content="{esc(og_alt)}" />
<meta name="twitter:card" content="summary_large_image" />
<link rel="icon" type="image/png" href="{{root}}assets/favicon.png" />
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Baloo+2:wght@700;800&family=Nunito:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<a class="skip" href="#main">Skip to the article</a>
<header class="top"><div class="top-in">
<a class="brand" href="{{root}}"><img src="{{root}}assets/favicon.png" alt="" width="36" height="36">Learning with Squish</a>
<nav aria-label="Main"><a href="{{root}}learn/">Parents’ Corner</a><a href="{{root}}printables/">Free printables</a><a href="{{root}}#books">The books</a></nav>
</div></header>
"""


FOOT = """<footer>
<p>General tips for families, not medical advice. Ask your pediatrician about your child.</p>
<p><a href="{root}learn/">Parents’ Corner</a> · <a href="{root}subscribe/">Join the Squish List</a> · <a href="{root}privacy/">Privacy</a></p>
<p>Konjo Publishing · Learning with Squish</p>
</footer>
</body>
</html>
"""


def page(path, body, title, desc, depth, schema=None, wide=False, pic=None):
    root = "../" * depth
    og = f"assets/learn/{pic}.jpg" if pic else "assets/og-image.jpg"
    out = head(title, desc, path, og, pic_alt(title) if pic else "Squish and Lilyan from the Learning with Squish books.").replace("{root}", root)
    cls = ' class="wide"' if wide else ""
    out += f'<main id="main"{cls}>\n{body}\n</main>\n'
    if schema:
        for sc in (schema if isinstance(schema, list) else [schema]):
            out += f'<script type="application/ld+json">{json.dumps(sc)}</script>\n'
    out += FOOT.replace("{root}", root)
    dest = BOOKS_DIR / path / "index.html"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(out, encoding="utf-8")
    return dest


def book_box(key, root):
    b = BOOKS[key]
    return f"""<div class="box">
<img src="{root}assets/covers/thumbs/{b["cover"]}.jpg" alt="Cover of {esc(b["name"])}" width="96" height="96" loading="lazy">
<div class="txt"><p class="kicker">The book that fits</p><h3>{esc(b["name"])}</h3>
<p>{esc(b["line"])}</p>
<a class="btn alt" href="https://www.amazon.com/dp/{b["asin"]}" target="_blank" rel="noopener" aria-label="See this book on Amazon: {esc(b["name"])}">See this book on Amazon</a></div>
</div>"""


def printable_box(key, root):
    p = PRINTABLES[key]
    return f"""<div class="box">
<div class="txt"><p class="kicker">Free printable</p><h3>{esc(p["name"])}</h3>
<p>{esc(p["line"])}</p>
<a class="btn" href="{root}{p["path"]}">Get the free {esc(p["short"])}</a></div>
</div>"""


def signup_box(root):
    return f"""<div class="box">
<div class="txt"><p class="kicker">Free for grown-ups</p><h3>Join the Squish List</h3>
<p>A free Squish story when you join, a few gift emails in your first month, then about one short email a week with a tip like this.</p>
<a class="btn" href="{root}subscribe/">Get the free story</a></div>
</div>"""


def pic_alt(title):
    return f"Squish and Lilyan illustration for: {title}"


def hero(key, title, root):
    return (f'<figure class="hero"><picture><source srcset="{root}assets/learn/{key}.webp" type="image/webp">'
            f'<img src="{root}assets/learn/{key}.jpg" alt="{esc(pic_alt(title))}" width="1200" height="630" fetchpriority="high"></picture></figure>')


def card_img(key, root):
    return f'<img src="{root}assets/learn/{key}-card.webp" alt="" width="600" height="315" loading="lazy">'


def crumbs_schema(items):
    return {"@context": "https://schema.org", "@type": "BreadcrumbList", "itemListElement": [
        {"@type": "ListItem", "position": i + 1, "name": n, "item": f"{SITE}/{u}"} for i, (n, u) in enumerate(items)]}


def build_article(a):
    pillar = PILLARS[a["pillar"]]
    path = f"learn/{a['pillar']}/{a['slug']}/"
    root = "../../../"
    parts = [
        f'<p class="crumbs"><a href="{root}learn/">Parents\' Corner</a> › <a href="{root}learn/{a["pillar"]}/">{esc(pillar["name"])}</a></p>',
        f"<h1>{esc(a['title'])}</h1>",
        hero(a["slug"], a["title"], root),
        f'<div class="answer"><strong>The short answer</strong>{inline(a["short"])}</div>',
    ]
    if a.get("moment"):
        parts.append(f'<p class="moment">{inline(a["moment"])}</p>')
    for sec in a["sections"]:
        parts.append(f"<h2>{esc(sec['h'])}</h2>")
        for p in sec.get("p", []):
            parts.append(f"<p>{inline(p)}</p>")
        if sec.get("steps"):
            parts.append(
                '<ol class="steps">'
                + "".join(f"<li>{inline(s)}</li>" for s in sec["steps"])
                + "</ol>"
            )
        if sec.get("points"):
            parts.append(
                '<ul class="points">'
                + "".join(f"<li>{inline(s)}</li>" for s in sec["points"])
                + "</ul>"
            )
    parts.append(
        f'<div class="tonight"><strong>Something silly to try tonight</strong>{inline(a["tonight"])}</div>'
    )
    parts.append('<section class="why"><h2>Why this works</h2><ul>')
    for claim, srcs in a["why"]:
        links = "; ".join(
            f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(n)}</a>' for n, u in srcs
        )
        parts.append(f"<li>{inline(claim)} ({links})</li>")
    parts.append("</ul>")
    if a.get("medical"):
        parts.append(
            '<p class="medical">This is general information, not medical advice. Ask your pediatrician about your child.</p>'
        )
    parts.append("</section>")
    boxes = []
    if a.get("printable"):
        boxes.append(printable_box(a["printable"], root))
    if a.get("book"):
        boxes.append(book_box(a["book"], root))
    boxes.append(signup_box(root))
    parts.append('<div class="boxes">' + "".join(boxes) + "</div>")
    rel = [x for x in ARTICLES if x["pillar"] == a["pillar"] and x["slug"] != a["slug"]][:3]
    if rel:
        parts.append(
            '<section class="related"><h2>More in '
            + esc(pillar["name"])
            + '</h2><div class="cards">'
        )
        for r in rel:
            parts.append(
                f'<a class="card" href="{root}learn/{r["pillar"]}/{r["slug"]}/">{card_img(r["slug"], root)}<h3>{esc(r["title"])}</h3><p>{esc(r["desc"])}</p></a>'
            )
        parts.append("</div></section>")
    schema = {
        "@context": "https://schema.org",
        "@type": "Article",
        "headline": a["title"],
        "description": a["desc"],
        "author": {"@type": "Person", "name": "Wes Scholl"},
        "publisher": {"@type": "Organization", "name": "Konjo Publishing"},
        "mainEntityOfPage": f"{SITE}/{path}",
        "image": f"{SITE}/assets/learn/{a['slug']}.jpg",
        "dateModified": BUILD_DATE,
        "inLanguage": "en-US",
        "abstract": re.sub(r"\*\*|\[|\]\([^)]*\)", "", a["short"]),
        "audience": {"@type": "PeopleAudience", "audienceType": "Parents of toddlers ages 1 to 4"},
    }
    bc = crumbs_schema([("Parents' Corner", "learn/"), (pillar["name"], f"learn/{a['pillar']}/"), (a["title"], path)])
    return page(path, "\n".join(parts), a["title"], a["desc"], 3, [schema, bc], pic=a["slug"])


def build_pillar(key):
    p = PILLARS[key]
    root = "../../"
    arts = [a for a in ARTICLES if a["pillar"] == key]
    parts = [
        f'<p class="crumbs"><a href="{root}learn/">Parents\' Corner</a></p>',
        f"<h1>{esc(p['name'])}</h1>",
        hero(f"p-{key}", p["name"], root),
        f'<p class="lead">{inline(p["intro"])}</p>',
    ]
    if arts:
        parts.append('<div class="cards">')
        for a in arts:
            parts.append(
                f'<a class="card" href="{a["slug"]}/">{card_img(a["slug"], root)}<h2>{esc(a["title"])}</h2><p>{esc(a["desc"])}</p></a>'
            )
        parts.append("</div>")
    else:
        parts.append(
            '<p class="soon">The first articles here are on the way. Join the Squish List to hear when they are up.</p>'
        )
    boxes = []
    if p.get("printable"):
        boxes.append(printable_box(p["printable"], root))
    if p.get("book"):
        boxes.append(book_box(p["book"], root))
    boxes.append(signup_box(root))
    parts.append('<div class="boxes">' + "".join(boxes) + "</div>")
    return page(
        f"learn/{key}/",
        "\n".join(parts),
        f"{p['name']}: help for parents of toddlers",
        p["desc"],
        2,
        [crumbs_schema([("Parents' Corner", "learn/"), (p["name"], f"learn/{key}/")])],
        wide=True,
        pic=f"p-{key}",
    )


def build_hub():
    root = "../"
    parts = [
        "<h1>Parents’ Corner</h1>",
        hero("hub", "Parents' Corner", root),
        '<p class="lead">Short, practical help for the hard parts of life with a toddler: potty, bedtime, big feelings and more, from Wes, the dad behind the Learning with Squish picture books for ages 1 to 4. '
        "Every tip links to the sources behind it, and many pages end with a free printable.</p>",
        '<div class="cards">',
    ]
    for key, p in PILLARS.items():
        n = sum(1 for a in ARTICLES if a["pillar"] == key)
        count = f"{n} article{'s' if n != 1 else ''}" if n else "Coming soon"
        parts.append(
            f'<a class="card" href="{key}/">{card_img("p-" + key, root)}<h2>{esc(p["name"])}</h2><p>{esc(p["desc"])}</p><span class="count">{count}</span></a>'
        )
    parts.append("</div>")
    parts.append('<h2>Start here</h2><div class="cards">')
    for a in [a for a in ARTICLES if a.get("featured")][:6]:
        parts.append(
            f'<a class="card" href="{a["pillar"]}/{a["slug"]}/">{card_img(a["slug"], root)}<h2>{esc(a["title"])}</h2><p>{esc(a["desc"])}</p></a>'
        )
    parts.append("</div>")
    parts.append('<div class="boxes">' + signup_box(root) + "</div>")
    desc = "Practical, sourced help for parents of toddlers: potty training, bedtime, routines, big feelings, reading together and more, with free printables."
    return page(
        "learn/",
        "\n".join(parts),
        "Parents' Corner: toddler help from Learning with Squish",
        desc,
        1,
        [{"@context": "https://schema.org", "@type": "CollectionPage", "name": "Parents' Corner", "url": f"{SITE}/learn/",
          "hasPart": [{"@type": "Article", "headline": a["title"], "url": f"{SITE}/learn/{a['pillar']}/{a['slug']}/"} for a in ARTICLES]}],
        wide=True,
        pic="hub",
    )


def build_printables():
    root = "../"
    parts = [
        "<h1>Free printables</h1>",
        hero("printables", "Free printables", root),
        '<p class="lead">Charts, checklists and kits with Squish and Lilyan. Each one is free; most ask only for an email so we can send it.</p>',
        '<div class="cards">',
    ]
    for p in PRINTABLES.values():
        parts.append(
            f'<a class="card" href="{root}{p["path"]}"><h2>{esc(p["name"])}</h2><p>{esc(p["line"])}</p></a>'
        )
    parts.append("</div>")
    desc = "Free printable toddler charts and kits from Learning with Squish: potty chart, bedtime chart, brushing chart, morning checklist and bedtime kit."
    return page("printables/", "\n".join(parts), "Free printables for toddlers", desc, 1, wide=True, pic="printables")


def main():
    made = [build_hub(), build_printables()]
    made += [build_pillar(k) for k in PILLARS]
    made += [build_article(a) for a in ARTICLES]
    for a in ARTICLES:
        assert a["pillar"] in PILLARS, a["slug"]
        if a.get("book"):
            assert a["book"] in BOOKS, a["slug"]
        if a.get("printable"):
            assert a["printable"] in PRINTABLES, a["slug"]
        assert len(a["why"]) >= 1 and all(len(s) >= 2 for _, s in a["why"]), (
            f"two sources needed: {a['slug']}"
        )
    print(f"wrote {len(made)} pages")


if __name__ == "__main__":
    main()
