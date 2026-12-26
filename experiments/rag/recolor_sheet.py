"""Sheet comparing the RAG variants:
content | base | fallback | full | full (recolor) | painting (recolor run, original) | painting (recolored)
        | full (style-first) | painting (style-first run).
Usage: python experiments/rag/recolor_sheet.py <group A|B> [out.png]"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import ORACLE, read_jobs, result_path, group

g = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else f"outputs/rag/bench_recolor/compare_{g}.png"
R0, R1, R2 = "outputs/rag/bench", "outputs/rag/bench_recolor", "outputs/rag/bench_stylefirst"
W = os.environ.get("WIKIART_DIR", "data/wikiart").rstrip("/") + "/"  # WikiArt root, see download_wikiart.py
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
cols = ["content", "base", "fallback", "full", "full (recolor)", "recolor: painting", "recolor: recolored",
        "full (style-first)", "style-first: painting"]
jobs = [j for j in read_jobs("experiments/jobs_rag.txt") if group(j[0]) == g and j[0] not in ORACLE.values()]


def chosen(root, n):
    """[(wikiart original, file actually added)] for each low cluster with an accepted painting."""
    rj = os.path.join(root, "retrieval", n, "retrieval.json")
    if not os.path.isfile(rj): return []
    res = []
    for c in json.load(open(rj))["low_clusters"]:
        for cand in c["candidates"]:
            if c.get("chosen") and c["chosen"] in (cand["path"], cand.get("used_path")):
                res.append((os.path.join(W, cand["path"]), cand.get("used_path") or os.path.join(W, cand["path"])))
                break
    return list(dict.fromkeys(res))


T = 200; sh = Image.new("RGB", (T * len(cols), 24 + len(jobs) * (T + 22)), "white"); d = ImageDraw.Draw(sh)
for j, c in enumerate(cols): d.text((j * T + 4, 5), c, fill="black", font=f)
for i, (n, content, styles) in enumerate(jobs):
    y = 24 + i * (T + 22)
    ch0, ch1, ch2 = chosen(R0, n), chosen(R1, n), chosen(R2, n)
    paths = [content] + [result_path(R0, n, v) for v in ["base", "fallback", "full"]] + \
            [result_path(R1, n, "full"), ch1[0][0] if ch1 else None, ch1[0][1] if ch1 else None] + \
            [result_path(R2, n, "full"), ch2[0][1] if ch2 else None]
    for j, p in enumerate(paths):
        if p and os.path.isfile(p):
            im = Image.open(p).convert("RGB"); im.thumbnail((T - 4, T - 4)); sh.paste(im, (j * T + 2, y))
    d.text((4, y + T + 3), n, fill="black", font=f)
    note = []
    for tag, ch in [("full", ch0), ("recolor", ch1), ("style-first", ch2)]:
        if not ch: note.append(f"{tag}: none accepted (= fallback)")
        elif len(ch) > 1: note.append(f"{tag}: +{len(ch) - 1} more")
    d.text((3 * T + 4, y + T + 3), "; ".join(note), fill="gray", font=f)
sh.save(out); print("wrote", out)
