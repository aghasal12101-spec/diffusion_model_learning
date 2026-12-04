"""Build a single self-contained HTML file with only the "对抗 flow 深读" branch (AFM / CAFM / CAMF).

Writes research_landscape/adversarial_flow_lectures.html. Run after editing the af-* chapters:
  python3 scripts/build_advflow.py
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent / "research_landscape"
CH_DIR = ROOT / "flowmap" / "ch"
IDS = ["af-intro", "af-afm1", "af-afm2", "af-cafm1", "af-cafm2", "af-ident", "af-cafm3", "af-camf1", "af-camf2", "af-summary"]
TITLE = "对抗 flow 深读讲义"


def script_safe(js: str) -> str:
    return js.replace("</", "<\\/")


def main():
    page = (ROOT / "flowmap_lectures.html").read_text(encoding="utf-8")

    # keep only the adversarial-flow branch in the chapter list
    m = re.search(r"const BR = \[\n(.*?)\n  \];", page, re.S)
    assert m, "BR array not found"
    branches = re.split(r"\n(?=    \[\")", m.group(1))
    adv = [b for b in branches if b.lstrip().startswith('["对抗 flow 深读"')]
    assert len(adv) == 1, "adversarial branch not found"
    page = page.replace(m.group(0), "const BR = [\n" + adv[0].rstrip().rstrip(",") + "\n  ];")

    # default chapter and titles
    page = page.replace('if (i < 0) id = "intro";', 'if (i < 0) id = "af-intro";')
    page = page.replace('load(FLAT.some(c => c.id === id) ? id : "intro");', 'load(FLAT.some(c => c.id === id) ? id : "af-intro");')
    page = page.replace("<title>少步生成精读讲义</title>", f"<title>{TITLE}</title>")
    page = page.replace('<div class="rail-title">少步生成精读讲义</div>', f'<div class="rail-title">{TITLE}</div>')
    page = page.replace('<div class="rail-sub">按分支逐篇精读，配二维交互实验</div>',
                        '<div class="rail-sub">AFM · CAFM · CAMF 逐节精读，配交互实验</div>')
    page = page.replace("<b>少步生成精读讲义</b>", f"<b>{TITLE}</b>")
    page = page.replace("· 少步生成精读讲义`", f"· {TITLE}`")
    assert '"af-intro"' in page

    # inline lab scripts and the chapter bundle (only the af-* chapters)
    chapters = {i: (CH_DIR / f"{i}.html").read_text(encoding="utf-8") for i in IDS}
    bundle = "window.FLOWMAP_CHAPTERS = " + json.dumps(chapters, ensure_ascii=False) + ";\n"
    tag_ch = '<script src="flowmap/chapters.js" charset="utf-8"></script>'
    assert tag_ch in page
    for name in re.findall(r'<script src="flowmap/(lab[\w]*\.js)" charset="utf-8"></script>', page):
        js = (ROOT / "flowmap" / name).read_text(encoding="utf-8")
        page = page.replace(f'<script src="flowmap/{name}" charset="utf-8"></script>', "<script>\n" + script_safe(js) + "\n</script>")
    page = page.replace(tag_ch, "<script>\n" + script_safe(bundle) + "\n</script>")

    head = ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n</head><body>\n')
    out = ROOT / "adversarial_flow_lectures.html"
    out.write_text(head + page + "\n</body></html>\n", encoding="utf-8")
    print("wrote", out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
