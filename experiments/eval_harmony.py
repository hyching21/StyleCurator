"""Compare harmonization variants per composite: a zoom grid + two numbers per variant.

  obj_lpips : LPIPS(harmonized, composite) inside the object mask  -> lower = object identity/shape kept
  obj_gram  : Gram distance (VGG16 relu1-4) between the object region of the harmonized image and the
              background painting                                    -> lower = object looks like the painting
  (the composite itself is listed as "composite" = the starting point: obj_lpips 0, obj_gram = how
   photographic the pasted object is)

Usage: python experiments/eval_harmony.py [names...]   (default: every content/harmony/<name>_mask.png)
Writes outputs/harmony/<name>_variants.png and outputs/harmony/harmony_metrics.csv
"""
import os
import sys
import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

import lpips  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_fallback import Gram, load, DEV  # noqa: E402

ORDER = ["base_c0.26", "base_c0.18", "global_c0.18", "obj0.30_bg0.18", "obj0.40_bg0.18",
         "fb_c0.26", "fb_obj0.30_bg0.18", "fb_obj0.40_bg0.18"]


def main(names):
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
    gram = Gram(lp)
    rows = []
    for name in names:
        h = os.path.join("content", "harmony")
        comp = load(os.path.join(h, f"{name}.png"))
        bg = load(os.path.join(h, f"{name}_bg.png"))
        alpha = np.asarray(Image.open(os.path.join(h, f"{name}_alpha.png")).convert("L")) > 128
        m = torch.from_numpy(alpha.astype(np.float32))[None, None].to(DEV)
        g_bg = gram.grams(bg)
        variants = [("composite", os.path.join(h, f"{name}.png"))]
        for v in ORDER:
            p = f"outputs/harmony/{name}__{v}/harmonized.png"
            if os.path.isfile(p):
                variants.append((v, p))
        metrics = {}
        for v, p in variants:
            x = load(p)
            with torch.no_grad():
                d = lp(x * 2 - 1, comp * 2 - 1)
            metrics[v] = (float((d * m).sum() / m.sum()), Gram.dist(gram.grams(x, m), g_bg))
            rows.append((name, v) + metrics[v])
            print(f"{name:16s} {v:15s} obj_lpips={metrics[v][0]:.3f} obj_gram={metrics[v][1]:.3f}")

        # grid: row 1 full image, row 2 zoom on the object (+ margin)
        ys, xs = np.where(alpha)
        pad = 30
        box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, 512), min(ys.max() + pad, 512))
        t = 260
        zh = int(t * (box[3] - box[1]) / (box[2] - box[0]))
        sheet = Image.new("RGB", (len(variants) * t, t + zh + 44), "white")
        dr = ImageDraw.Draw(sheet)
        for i, (v, p) in enumerate(variants):
            im = Image.open(p).convert("RGB").resize((512, 512))
            sheet.paste(im.resize((t, t)), (i * t, 0))
            sheet.paste(im.crop(box).resize((t, zh), Image.LANCZOS), (i * t, t + 4))
            dr.text((i * t + 4, t + zh + 8), v, fill="black")
            dr.text((i * t + 4, t + zh + 24), f"obj_lpips {metrics[v][0]:.2f}  obj_gram {metrics[v][1]:.2f}", fill="black")
        sheet.save(f"outputs/harmony/{name}_variants.png")

    with open("outputs/harmony/harmony_metrics.csv", "w") as f:
        f.write("name,variant,obj_lpips,obj_gram\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(os.path.basename(p)[:-9] for p in glob.glob("content/harmony/*_mask.png")
                                   if not os.path.basename(p).startswith("test_"))
    main(names)
