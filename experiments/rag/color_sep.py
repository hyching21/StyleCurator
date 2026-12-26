"""Colour / texture separation for hard regions (no RAG), as a post-process on a finished result.

Texture and brush strokes stay what StyleGallery produced (the fallback result); only the colour of the hard
regions (match < tau) is replaced, aligned to "the object's own colour + the gallery's palette":
  palette   P = k-means (Lab, k colours) of the original gallery paintings' pixels
  per pixel of a hard region R (content Lab c, result Lab r):
    p      = nearest palette colour to c                           (the painting's version of the object's colour)
    ab*    = blur( lam * p_ab + (1 - lam) * c_ab )                  (low-frequency target chroma, capped at the
                                                                     gallery's chroma_pct-th percentile chroma)
    ab_out = ab* + hf * (r_ab - blur(r_ab))                         (keep the result's chroma brush variation)
    L_out  = (r_L - mean_R r_L) / std_R r_L * s* + m*               (result's luminance texture, re-levelled to
             m*, s* = mean of (content, palette-mapped) L stats in R  the object's own brightness)
  out = feathered-mask blend of the recoloured image into the result.

Writes <out>/full/<name>/result.png (plus base/ and fallback/ copied from --src, so eval_rag.py can read the root;
"full" in that root = this method).

Usage: python experiments/rag/color_sep.py [--src outputs/rag/bench] [--variant fallback] [--out outputs/rag/bench_colorsep]
"""
import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import ORACLE, group, read_jobs  # noqa: E402

S = 512


def lab(im):
    return cv2.cvtColor(np.asarray(im.convert("RGB").resize((S, S)), dtype=np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def palette(styles, k):
    px = np.concatenate([lab(Image.open(s)).reshape(-1, 3)[::7] for s in styles]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, _, centers = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers


def recolor_regions(res, content, styles, low_mask, a):
    r, c = lab(res), lab(content)
    P = palette(styles, a.k)
    m = low_mask
    d = ((c[m][:, None, :] - P[None]) ** 2).sum(-1)
    p = np.zeros_like(c)
    p[m] = P[d.argmin(1)]
    blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    # target chroma (only defined inside the region; fill outside with the result so the blur does not bleed)
    t_ab = r[..., 1:].copy()
    t_ab[m] = a.lam * p[m][:, 1:] + (1 - a.lam) * c[m][:, 1:]
    t_ab = blur(t_ab, a.sigma)
    # never more saturated than the gallery itself (e.g. a pencil-sketch gallery stays nearly grey)
    gal = np.concatenate([lab(Image.open(s)).reshape(-1, 3)[::7] for s in styles])
    cmax = np.percentile(np.linalg.norm(gal[:, 1:], axis=1), a.chroma_pct)
    cn = np.linalg.norm(t_ab, axis=-1, keepdims=True)
    t_ab = t_ab * np.minimum(1.0, cmax / (cn + 1e-6))
    out = r.copy()
    out[..., 1:] = t_ab + a.hf * (r[..., 1:] - blur(r[..., 1:], a.sigma))
    rl = r[..., 0][m]
    m_t = 0.5 * (c[..., 0][m].mean() + p[..., 0][m].mean())
    s_t = 0.5 * (c[..., 0][m].std() + p[..., 0][m].std())
    out[..., 0] = (r[..., 0] - rl.mean()) / (rl.std() + 1e-6) * s_t + m_t
    out[..., 0] = np.clip(out[..., 0], 0, 100)
    out[..., 1:] = np.clip(out[..., 1:], -127, 127)
    w = blur(m.astype(np.float32), a.feather)[..., None]
    mix = w * out + (1 - w) * r
    rgb = np.clip(cv2.cvtColor(mix.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


def main(a):
    for v in ["base", "fallback"]:
        if not os.path.exists(os.path.join(a.out, v)):
            shutil.copytree(os.path.join(a.src, v), os.path.join(a.out, v))
    for name, content, styles in read_jobs(a.jobs):
        if group(name) not in "AB" or name in ORACLE.values():
            continue
        src = os.path.join(a.src, a.variant, name, "result.png")
        scan = os.path.join(a.scan, name)
        matches = json.load(open(os.path.join(scan, "matches.json")))
        lab64 = np.load(os.path.join(scan, "clusters.npy"))
        # same hard regions RAG works on (retrieve.py): the max_clusters largest clusters with match < tau, area >= min_area
        low = sorted([(k, v) for k, v in matches.items() if v["similarity"] < a.tau and v.get("area", 1) >= a.min_area],
                     key=lambda kv: -kv[1].get("area", 0))[:a.max_clusters]
        low = [int(k) for k, _ in low]
        mask = cv2.resize(np.isin(lab64, low).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST).astype(bool)
        od = os.path.join(a.out, "full", name)
        os.makedirs(od, exist_ok=True)
        out = recolor_regions(Image.open(src), Image.open(content), styles, mask, a) if mask.any() else Image.open(src)
        out.save(os.path.join(od, "result.png"))
        json.dump({"src": src, "low_clusters": low, "mask_frac": float(mask.mean()), **vars(a)},
                  open(os.path.join(od, "color_sep.json"), "w"), indent=2)
        print(f"{name:24s} low {low} ({mask.mean():.0%} of image)", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", default="experiments/jobs_rag.txt")
    p.add_argument("--scan", default="outputs/rag_scan")
    p.add_argument("--src", default="outputs/rag/bench")
    p.add_argument("--variant", default="fallback")
    p.add_argument("--out", default="outputs/rag/bench_colorsep")
    p.add_argument("--tau", type=float, default=0.35)
    p.add_argument("--min_area", type=float, default=0.10)
    p.add_argument("--max_clusters", type=int, default=2)
    p.add_argument("--k", type=int, default=12, help="palette size")
    p.add_argument("--lam", type=float, default=0.8, help="weight of the palette colour vs the object's own colour")
    p.add_argument("--chroma_pct", type=float, default=95, help="cap target chroma at this percentile of the gallery's")
    p.add_argument("--sigma", type=float, default=4.0, help="chroma blur (px at 512)")
    p.add_argument("--hf", type=float, default=0.5, help="how much of the result's own chroma detail to keep")
    p.add_argument("--feather", type=float, default=6.0, help="mask feather (px at 512)")
    main(p.parse_args())
