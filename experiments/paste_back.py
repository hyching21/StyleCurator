"""Harmonization post-process: keep the stylized object, restore the original painting everywhere else.

StyleGallery re-renders the whole image, so the painting background drifts a little. For painterly
harmonization only the pasted object should change:
    final = result * a + painting * (1 - a),  a = object alpha, dilated a few px and feathered
so the stylized object's edge blends into the untouched painting.

Usage: python experiments/paste_back.py <run_dir> <name> [--grow 6] [--feather 4]
  <run_dir>: output folder of run_match_test.py (has result.png)
  <name>   : the --name given to make_composite.py (reads content/harmony/<name>_{bg,alpha}.png)
Writes <run_dir>/harmonized.png and <run_dir>/harmonized_compare.png (composite | StyleGallery | harmonized)
"""
import os
import argparse

import numpy as np
from PIL import Image, ImageFilter, ImageDraw


def main(a):
    h = os.path.join("content", "harmony")
    comp = Image.open(os.path.join(h, f"{a.name}.png")).convert("RGB")
    bg = Image.open(os.path.join(h, f"{a.name}_bg.png")).convert("RGB")
    alpha = Image.open(os.path.join(h, f"{a.name}_alpha.png")).convert("L")
    res = Image.open(os.path.join(a.run_dir, "result.png")).convert("RGB").resize(bg.size, Image.BICUBIC)

    m = alpha.point(lambda v: 255 if v > 128 else 0)
    if a.grow > 0:
        m = m.filter(ImageFilter.MaxFilter(2 * a.grow + 1))  # include a thin ring so the edge gets restyled too
    if a.feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(a.feather))
    w = np.asarray(m, dtype=np.float32)[..., None] / 255
    out = np.asarray(res, np.float32) * w + np.asarray(bg, np.float32) * (1 - w)
    out = Image.fromarray(out.clip(0, 255).astype(np.uint8))
    out.save(os.path.join(a.run_dir, "harmonized.png"))

    t = 512
    sheet = Image.new("RGB", (3 * t, t + 22), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, label) in enumerate([(comp, "composite (input)"), (res, "StyleGallery output (whole image)"),
                                     (out, "harmonized (object only, background restored)")]):
        sheet.paste(im.resize((t, t)), (i * t, 0))
        d.text((i * t + 5, t + 5), label, fill="black")
    sheet.save(os.path.join(a.run_dir, "harmonized_compare.png"))
    print("wrote", os.path.join(a.run_dir, "harmonized.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("name")
    p.add_argument("--grow", type=int, default=6)
    p.add_argument("--feather", type=int, default=4)
    main(p.parse_args())
