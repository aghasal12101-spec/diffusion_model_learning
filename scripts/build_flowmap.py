"""Bundle the flow map lecture fragments so the page works when opened from disk.

Writes:
  research_landscape/flowmap/chapters.js            all chapter fragments as one script
  research_landscape/flowmap_lectures_standalone.html  single self-contained file (lab.js + chapters inlined)

Run after editing anything under research_landscape/flowmap/ch/:
  python3 scripts/build_flowmap.py
"""
import json
import re
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent / "research_landscape"
CH_DIR = ROOT / "flowmap" / "ch"
IDS = ["intro", "fmm", "shortcut", "meanflow", "selfdistill", "ayf", "tvm", "imf", "pmf",
       "mfvar", "esc", "temf", "soflow", "emf", "cumflow", "otnfm", "summary",
       "dist-intro", "imm", "diffratio", "drifting", "wflow", "priming", "dist-summary",
       "dmd-intro", "dmd", "dmd2", "ddmd", "amd", "dmdr", "rdm", "advdmd", "dfd", "dymd", "dmd-summary",
       "cm-intro", "cm", "ect", "scm", "facm", "rcm", "decm", "cm-summary",
       "adv-intro", "apt", "seedvr2", "afm", "nextgan", "adv-summary",
       "rf", "instaflow", "rfimprove", "rf-summary",
       "ext-intro", "fmlm", "didi", "t3d", "coupling", "mfm", "vfm", "fmgrpo", "ext-summary",
       "af-intro", "af-afm1", "af-afm2", "af-cafm1", "af-cafm2", "af-ident", "af-cafm3", "af-camf1", "af-camf2", "af-summary"]


def script_safe(js: str) -> str:
    # keep "</script>" (and any "</") inside string literals from closing an inline <script>
    return js.replace("</", "<\\/")


def main():
    chapters = {i: (CH_DIR / f"{i}.html").read_text(encoding="utf-8") for i in IDS}
    bundle = ("// 自动生成：python3 scripts/build_flowmap.py。请修改 flowmap/ch/*.html 后重新生成。\n"
              "window.FLOWMAP_CHAPTERS = " + json.dumps(chapters, ensure_ascii=False) + ";\n")
    (ROOT / "flowmap" / "chapters.js").write_text(script_safe(bundle), encoding="utf-8")

    page = (ROOT / "flowmap_lectures.html").read_text(encoding="utf-8")
    tag_ch = '<script src="flowmap/chapters.js" charset="utf-8"></script>'
    assert tag_ch in page, "chapters.js tag not found"
    tags = re.findall(r'<script src="flowmap/(lab[\w]*\.js)" charset="utf-8"></script>', page)
    assert "lab.js" in tags, "lab.js tag not found"
    for name in tags:
        js = (ROOT / "flowmap" / name).read_text(encoding="utf-8")
        page = page.replace(f'<script src="flowmap/{name}" charset="utf-8"></script>', "<script>\n" + script_safe(js) + "\n</script>")
    page = page.replace(tag_ch, "<script>\n" + script_safe(bundle) + "\n</script>")
    head = ('<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">\n</head><body>\n')
    (ROOT / "flowmap_lectures_standalone.html").write_text(head + page + "\n</body></html>\n", encoding="utf-8")
    print("wrote chapters.js and flowmap_lectures_standalone.html")


if __name__ == "__main__":
    main()
