"""One overview sheet of every harmonization composite: object zoom per variant + its metrics.

Rows = composites, columns = composite | base_c0.26 | base_c0.18 | obj0.30_bg0.18 | obj0.40_bg0.18,
plus a small thumbnail of the whole harmonized image (obj0.30) on the left.
Reads outputs/harmony/harmony_metrics.csv (run eval_harmony.py first).
Usage: python experiments/harmony_overview.py [out.png] [names...]
"""
import os
import sys
import csv
import glob
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLS = os.environ["HCOLS"].split(",") if os.environ.get("HCOLS") else ["composite", "base_c0.26", "base_c0.18", "obj0.30_bg0.18", "obj0.40_bg0.18"]
T = 200


def font(sz):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.isfile(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def main(out, names):
    met = {}
    with open("outputs/harmony/harmony_metrics.csv") as f:
        for r in csv.DictReader(f):
            met[(r["name"], r["variant"])] = (float(r["obj_lpips"]), float(r["obj_gram"]))
    f_big, f_small = font(16), font(13)
    head = 30
    W = T * (len(COLS) + 1) + 10
    H = head + len(names) * (T + 38)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((5, 6), "whole (obj0.30)", fill="black", font=f_big)
    for j, c in enumerate(COLS):
        d.text(((j + 1) * T + 10, 6), c, fill="black", font=f_big)
    for i, n in enumerate(names):
        y = head + i * (T + 38)
        h = os.path.join("content", "harmony")
        alpha = np.asarray(Image.open(os.path.join(h, f"{n}_alpha.png")).convert("L")) > 128
        ys, xs = np.where(alpha)
        cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        half = min(max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 + 25, 256)
        cx, cy = min(max(cx, half), 512 - half), min(max(cy, half), 512 - half)  # keep the crop inside the image
        box = tuple(int(v) for v in (cx - half, cy - half, cx + half, cy + half))
        whole = f"outputs/harmony/{n}__obj0.30_bg0.18/harmonized.png"
        if os.path.isfile(whole):
            sheet.paste(Image.open(whole).convert("RGB").resize((T, T)), (0, y))
        mj = f"outputs/harmony/{n}__base_c0.26/matches.json"
        sub = n
        if os.path.isfile(mj):
            # the mask region becomes the highest cluster id (pipeline.update_clusters_with_mask)
            m = json.load(open(mj))
            m = m[max(m, key=int)]
            sub += f"\nobj→{os.path.splitext(os.path.basename(m['style_image']))[0]} ({m['similarity']:.2f})"
        d.text((4, y + T + 3), sub, fill="black", font=f_small)
        for j, c in enumerate(COLS):
            p = os.path.join(h, f"{n}.png") if c == "composite" else f"outputs/harmony/{n}__{c}/harmonized.png"
            if not os.path.isfile(p):
                continue
            im = Image.open(p).convert("RGB").resize((512, 512))
            sheet.paste(im.crop(box).resize((T, T), Image.LANCZOS), ((j + 1) * T + 10, y))
            if (n, c) in met and c != "composite":
                lp, g = met[(n, c)]
                d.text(((j + 1) * T + 14, y + T + 3), f"lpips {lp:.2f}  gram {g:.1f}", fill="black", font=f_small)
            elif (n, c) in met:
                d.text(((j + 1) * T + 14, y + T + 3), f"gram {met[(n, c)][1]:.1f}", fill="black", font=f_small)
    sheet.save(out)
    print("wrote", out)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "outputs/harmony/overview.png"
    names = sys.argv[2:] or sorted(os.path.basename(p)[:-9] for p in glob.glob("content/harmony/*_mask.png")
                                   if not os.path.basename(p).startswith("test_"))
    main(out, names)
