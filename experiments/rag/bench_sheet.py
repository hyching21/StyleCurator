"""Visual sheet of the RAG benchmark: content | base | fallback | noverify | full | added painting(s) | oracle.
Usage: python experiments/rag/bench_sheet.py <group A|B|C> [out.png] [root=outputs/rag/bench]"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import ORACLE, read_jobs, result_path, group

g = sys.argv[1]; root = sys.argv[3] if len(sys.argv) > 3 else "outputs/rag/bench"
out = sys.argv[2] if len(sys.argv) > 2 else f"{root}/sheet_{g}.png"
W = os.environ.get("WIKIART_DIR", "data/wikiart").rstrip("/") + "/"  # WikiArt root, see download_wikiart.py
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
cols = ["content", "base", "fallback", "noverify", "full", "added (verified)", "oracle"]
jobs = [j for j in read_jobs("experiments/jobs_rag.txt") if group(j[0]) == g and j[0] not in ORACLE.values()]
T = 200; sh = Image.new("RGB", (T * len(cols), 24 + len(jobs) * (T + 22)), "white"); d = ImageDraw.Draw(sh)
for j, c in enumerate(cols): d.text((j * T + 4, 5), c, fill="black", font=f)
for i, (n, content, styles) in enumerate(jobs):
    y = 24 + i * (T + 22)
    rj = os.path.join(root, "retrieval", n, "retrieval.json")
    chosen = [c["chosen"] for c in json.load(open(rj))["low_clusters"] if c.get("chosen")] if os.path.isfile(rj) else []
    paths = [content] + [result_path(root, n, v) for v in ["base", "fallback", "noverify", "full"]] + \
            [os.path.join(W, chosen[0]) if chosen else None, result_path(root, n, "oracle")]
    for j, p in enumerate(paths):
        if p and os.path.isfile(p):
            im = Image.open(p).convert("RGB"); im.thumbnail((T - 4, T - 4)); sh.paste(im, (j * T + 2, y))
    d.text((4, y + T + 3), n, fill="black", font=f)
    if not chosen and g != "C": d.text((5 * T + 4, y + T + 3), "none accepted (= fallback)", fill="gray", font=f)
    elif len(chosen) > 1: d.text((5 * T + 4, y + T + 3), f"+{len(chosen) - 1} more", fill="gray", font=f)
sh.save(out); print("wrote", out)
