"""Sheet for the last two experiments:
content | gallery[0] | base | fallback | RAG+recolor+Gram gate | added painting (recolored) | fallback + colour separation
Usage: python experiments/rag/final_sheet.py <group A|B> [out.png]"""
import json, os, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import ORACLE, read_jobs, result_path, group

g = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else f"outputs/rag/final_{g}.png"
B, G, C = "outputs/rag/bench", "outputs/rag/bench_recolor_gate", "outputs/rag/bench_colorsep"
W = os.environ.get("WIKIART_DIR", "data/wikiart").rstrip("/") + "/"  # WikiArt root, see download_wikiart.py
f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
cols = ["content", "gallery (1 of)", "base", "fallback", "RAG+recolor+gate", "added (recolored)", "fallback+color sep"]
jobs = [j for j in read_jobs("experiments/jobs_rag.txt") if group(j[0]) == g and j[0] not in ORACLE.values()]
T = 200; sh = Image.new("RGB", (T * len(cols), 24 + len(jobs) * (T + 22)), "white"); d = ImageDraw.Draw(sh)
for j, c in enumerate(cols): d.text((j * T + 4, 5), c, fill="black", font=f)
for i, (n, content, styles) in enumerate(jobs):
    y = 24 + i * (T + 22)
    r = json.load(open(f"{G}/retrieval/{n}/retrieval.json"))
    ch = [c["chosen"] for c in r["low_clusters"] if c.get("chosen")]
    rej = sum(1 for c in r["low_clusters"] if c.get("chosen_before_gate") and not c.get("chosen"))
    paths = [content, styles[0], result_path(B, n, "base"), result_path(B, n, "fallback"), result_path(G, n, "full"),
             (ch[0] if os.path.isabs(ch[0]) else W + ch[0]) if ch else None, result_path(C, n, "full")]
    for j, p in enumerate(paths):
        if p and os.path.isfile(p):
            im = Image.open(p).convert("RGB"); im.thumbnail((T - 4, T - 4)); sh.paste(im, (j * T + 2, y))
    d.text((4, y + T + 3), n, fill="black", font=f)
    note = "no painting (= fallback)" if not ch else (f"+{len(ch) - 1} more" if len(ch) > 1 else "")
    if rej: note += f"; gate rejected {rej} region(s)"
    d.text((4 * T + 4, y + T + 3), note.strip("; "), fill="gray", font=f)
sh.save(out); print("wrote", out)
