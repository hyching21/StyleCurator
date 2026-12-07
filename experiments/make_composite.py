"""Paste a cut-out object (PNG with alpha) onto a painting -> composite + foreground mask for StyleGallery.

Usage:
  python experiments/make_composite.py --object objects/cat.png --background style/Romanticism/Romanticism001.png \
      --name cat_R001 [--scale 0.45] [--x 0.5] [--y 0.62]
  --scale : object height as a fraction of the 512px canvas (keeps aspect ratio)
  --x/--y : object center as a fraction of width/height (0..1)

Writes (all 512x512, the size StyleGallery works at):
  content/harmony/<name>.png            composite = the content image
  content/harmony/<name>_mask.png       white = object, black = "let StyleGallery cluster it" (--content_mask_path)
  content/harmony/<name>_bg.png         the painting alone (used to paste the background back afterwards)
  content/harmony/<name>_alpha.png      soft alpha of the object (for feathered paste-back)
"""
import os
import argparse

import numpy as np
from PIL import Image

S = 512


def main(a):
    obj = Image.open(a.object)
    if obj.mode not in ("RGBA", "LA") and not (obj.mode == "P" and "transparency" in obj.info):
        raise SystemExit(f"{a.object} has no alpha channel (mode={obj.mode}); cut it out first (e.g. rembg / SAM).")
    obj = obj.convert("RGBA")
    # crop to the object's bounding box so --scale refers to the object itself, not empty margins
    bb = obj.getchannel("A").point(lambda v: 255 if v > 10 else 0).getbbox()
    if bb is None:
        raise SystemExit("alpha channel is completely transparent")
    obj = obj.crop(bb)

    bg = Image.open(a.background).convert("RGB").resize((S, S), Image.BICUBIC)
    h = int(S * a.scale)
    w = int(obj.width * h / obj.height)
    if w > S:
        w, h = S, int(obj.height * S / obj.width)
    obj = obj.resize((w, h), Image.LANCZOS)
    x0 = int(a.x * S - w / 2)
    y0 = int(a.y * S - h / 2)
    x0, y0 = min(max(x0, 0), S - w), min(max(y0, 0), S - h)

    comp = bg.copy()
    comp.paste(obj, (x0, y0), obj)
    alpha = Image.new("L", (S, S), 0)
    alpha.paste(obj.getchannel("A"), (x0, y0))
    hard = alpha.point(lambda v: 255 if v > 128 else 0)
    mask = Image.merge("RGB", (hard, hard, hard))  # white object / black elsewhere

    fg_cells = (np.asarray(hard.resize((64, 64), Image.NEAREST)) > 0).sum()
    out = os.path.join("content", "harmony")
    os.makedirs(out, exist_ok=True)
    comp.save(os.path.join(out, f"{a.name}.png"))
    mask.save(os.path.join(out, f"{a.name}_mask.png"))
    bg.save(os.path.join(out, f"{a.name}_bg.png"))
    alpha.save(os.path.join(out, f"{a.name}_alpha.png"))
    print(f"object {w}x{h}px at ({x0},{y0}); covers {fg_cells} of 4096 cells at 64x64"
          + ("  <-- WARNING: < 20 cells, StyleGallery will drop it; use a larger --scale" if fg_cells < 20 else ""))
    print("wrote", os.path.join(out, a.name) + "{,_mask,_bg,_alpha}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--object", required=True)
    p.add_argument("--background", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--scale", type=float, default=0.45)
    p.add_argument("--x", type=float, default=0.5)
    p.add_argument("--y", type=float, default=0.62)
    main(p.parse_args())
