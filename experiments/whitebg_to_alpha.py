"""Turn a product/studio photo on a plain white background into a real cut-out (PNG with alpha).

Near-white pixels connected to the image border = background (flood fill), so white highlights
inside the object survive. Small holes are filled and the edge is slightly softened.

Usage: python experiments/whitebg_to_alpha.py <in.png> <out.png> [--thr 235]
  --thr: a pixel counts as background if min(R,G,B) >= thr
"""
import argparse

import cv2
import numpy as np
from PIL import Image


def main(a):
    rgb = np.asarray(Image.open(a.inp).convert("RGB"))
    h, w = rgb.shape[:2]
    whiteish = (rgb.min(axis=2) >= a.thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(whiteish, connectivity=4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(border)) & (whiteish > 0)
    # background trapped inside the object (kettle handle gap, between legs): enclosed regions that are
    # *pure* white (mean min-channel >= hole_thr). Object highlights are greyer (~240) and stay.
    mins = rgb.min(axis=2)
    for i in range(1, n):
        if i in border:
            continue
        sel = lab == i
        if sel.sum() >= a.min_hole and mins[sel].mean() >= a.hole_thr:
            bg |= sel
    fg = (~bg).astype(np.uint8) * 255
    # keep the largest foreground blob (drops dust / stray pixels), fill its holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(lab == keep, 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    alpha = cv2.GaussianBlur(fg, (3, 3), 0)
    out = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    out.save(a.out)
    print(f"{a.out}: foreground {np.mean(fg > 0)*100:.1f}% of {w}x{h}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--thr", type=int, default=235)
    p.add_argument("--hole_thr", type=float, default=250, help="enclosed white region counts as background if its mean min(R,G,B) >= this")
    p.add_argument("--min_hole", type=int, default=300, help="ignore enclosed white regions smaller than this (px)")
    main(p.parse_args())
