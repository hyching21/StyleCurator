"""Overview sheet of candidate runs: content | original StyleGallery result, with the lowest big-cluster match.

Usage: python experiments/rag/base_overview.py [out.png] [name_regex]
Reads experiments/jobs_rag_candidates.txt, outputs/rag_scan/<name>/matches.json, outputs/rag/base/<name>/result.png
"""
import glob
import json
import os
import re
import sys

from PIL import Image, ImageDraw, ImageFont


def main(out, regex):
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    jobs = {}
    for line in open("experiments/jobs_rag_candidates.txt"):
        if line.strip() and not line.lstrip().startswith("#"):
            n, c, *s = line.split()
            files = []
            for x in s:
                files += sorted(glob.glob(x)) or [x]
            jobs[n] = (c, files)
    names = sorted(n for n in jobs if re.search(regex, n) and os.path.isfile(f"outputs/rag/base/{n}/result.png"))
    T, per = 220, 3
    rows = (len(names) + per - 1) // per
    sh = Image.new("RGB", (per * (2 * T + 20), max(rows, 1) * (T + 40)), "white")
    d = ImageDraw.Draw(sh)
    for i, n in enumerate(names):
        x, y = (i % per) * (2 * T + 20), (i // per) * (T + 40)
        c, s = jobs[n]
        for j, p in enumerate([c, f"outputs/rag/base/{n}/result.png"]):
            sh.paste(Image.open(p).convert("RGB").resize((T, T)), (x + j * T, y))
        m = json.load(open(f"outputs/rag_scan/{n}/matches.json"))
        big = [v for v in m.values() if v.get("area", 1) >= 0.1]
        lo = min(big, key=lambda v: v["similarity"])
        gal = os.path.basename(os.path.dirname(s[0]))
        d.text((x + 2, y + T + 3), f"{n}\n{gal} x{len(s)}   lowest {lo['similarity']:.2f} (area {lo['area']:.2f})",
               fill="black", font=f)
    sh.save(out)
    print(f"wrote {out} ({len(names)} runs)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rag/base_overview.png", sys.argv[2] if len(sys.argv) > 2 else ".")
