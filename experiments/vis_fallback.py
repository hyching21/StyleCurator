"""Detailed base-vs-global visual comparison for one case.

Usage: python experiments/vis_fallback.py <case_dir_prefix> [--tau 0.35] [--out file.png]
  e.g. python experiments/vis_fallback.py outputs/fallback/gB_model_OilPainting_all
expects <prefix>__base and <prefix>__global (optionally __weak) next to each other.

Row 1: content | content clusters (fallback clusters hatched, with score + matched source) |
       base | global | where global changed the image (|global - base|)
Row 2: zoomed crop of the largest fallback cluster: content | base | global, and the style region
       the base run copied it from (the low-confidence source)
Row 3: the style gallery (global fallback uses all of it), base-matched source regions outlined
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils  # noqa: E402

S = 512
PAL = plt.get_cmap("tab10").colors


def img(p):
    return np.asarray(Image.open(p).convert("RGB").resize((S, S), Image.BICUBIC)).astype(np.float32) / 255


def mask512(m64):
    return np.array(Image.fromarray(m64.astype(np.uint8)).resize((S, S), Image.NEAREST))


def cached_mask(path):
    return torch.load(utils.get_route(path), weights_only=False, map_location="cpu")["mask"].cpu().numpy().reshape(64, 64)


def bbox(m, pad=24):
    ys, xs = np.where(m)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, S)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, S)
    return y0, y1, x0, x1


def main(a):
    base_dir, glob_dir = a.prefix + "__base", a.prefix + "__global"
    args = json.load(open(os.path.join(base_dir, "args.json")))
    matches = {int(k): v for k, v in json.load(open(os.path.join(base_dir, "matches.json"))).items()}
    con, base, glob_ = img(args["content_image"]), img(os.path.join(base_dir, "result.png")), img(os.path.join(glob_dir, "result.png"))
    styles = [img(p) for p in args["style_images"]]
    cm = mask512(cached_mask(args["content_image"]))
    cids = sorted(matches)
    color = {c: PAL[i % 10] for i, c in enumerate(cids)}
    low = [c for c in cids if matches[c]["similarity"] < a.tau]

    fig = plt.figure(figsize=(20, 12.5))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.62], hspace=0.28, wspace=0.06)

    def show(ax, im, title, fs=10):
        ax.imshow(np.clip(im, 0, 1)); ax.set_title(title, fontsize=fs); ax.axis("off")

    # ---------- row 1 ----------
    show(fig.add_subplot(gs[0, 0]), con, "content")
    ax = fig.add_subplot(gs[0, 1])
    ov = con.copy() * 0.45
    for c in cids:
        ov[cm == c] += 0.55 * np.array(color[c])
    ax.imshow(np.clip(ov, 0, 1)); ax.axis("off")
    for c in low:  # hatch fallback clusters
        ax.contourf((cm == c).astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
    ax.set_title(f"content clusters (hatched = fallback, score < {a.tau})", fontsize=10)
    show(fig.add_subplot(gs[0, 2]), base, "base (original method)")
    show(fig.add_subplot(gs[0, 3]), glob_, "global fallback")
    ax = fig.add_subplot(gs[0, 4])
    diff = np.abs(glob_ - base).mean(2)
    ax.imshow(diff, cmap="magma", vmin=0, vmax=max(0.25, float(np.percentile(diff, 99))))
    for c in low:
        ax.contour((cm == c).astype(float), levels=[0.5], colors="cyan", linewidths=1)
    ax.set_title("|global - base|  (cyan = fallback clusters)", fontsize=10); ax.axis("off")

    # ---------- row 2: zoom on the largest fallback cluster ----------
    if low:
        c = max(low, key=lambda k: (cm == k).sum())
        y0, y1, x0, x1 = bbox(cm == c)
        m = matches[c]
        for j, (im, t) in enumerate([(con, f"content  (zoom on c{c})"), (base, "base"), (glob_, "global")]):
            show(fig.add_subplot(gs[1, j]), im[y0:y1, x0:x1], t)
        sm = mask512(cached_mask(args["style_images"][m["style_dict_index"]]))
        src = styles[m["style_dict_index"]].copy()
        src[sm != m["style_cluster"]] *= 0.25
        show(fig.add_subplot(gs[1, 3]), src,
             f"base copied c{c} from: {m['style_image']} s{m['style_cluster']} (score {m['similarity']:.2f})", 9)
        ax = fig.add_subplot(gs[1, 4])
        region = cm == c
        ax.axis("off")
        lines = [f"c{k} {matches[k]['similarity']:.2f} -> {os.path.splitext(matches[k]['style_image'])[0]}:s{matches[k]['style_cluster']}"
                 + ("  [FB]" if k in low else "") for k in cids] + ["",
                 f"zoom: cluster c{c} = {region.mean()*100:.0f}% of image",
                 f"mean |global-base| inside c{c}: {diff[region].mean():.3f}",
                 f"mean |global-base| elsewhere: {diff[~np.isin(cm, low)].mean():.3f}" if (~np.isin(cm, low)).any()
                 else "all clusters fell back",
                 "",
                 "base: regional style loss from the",
                 "      low-confidence source region",
                 "global: keys/values of ALL gallery",
                 f"      images ({len(styles)}) for this cluster"]
        ax.text(0, 0.95, "\n".join(lines), va="top", fontsize=10, family="monospace")
    # ---------- row 3: gallery ----------
    sub = gs[2, :].subgridspec(1, max(len(styles), 5), wspace=0.04)
    used = {}
    for c, m in matches.items():
        used.setdefault(m["style_dict_index"], []).append((c, m["style_cluster"]))
    for i, (sp, s) in enumerate(zip(args["style_images"], styles)):
        ax = fig.add_subplot(sub[0, i]); ax.imshow(s); ax.axis("off")
        name = os.path.splitext(os.path.basename(sp))[0]
        if i in used:
            sm = mask512(cached_mask(sp))
            for c, sc in used[i]:
                ax.contour((sm == sc).astype(float), levels=[0.5], colors=[color[c]], linewidths=2)
            name += "  <- " + ",".join(f"c{c}" for c, _ in used[i])
        ax.set_title(name, fontsize=8)
    fig.suptitle(os.path.basename(a.prefix) + f"   |   gallery = {len(styles)} images, outlines = regions base copied from",
                 fontsize=12)
    out = a.out or os.path.join(glob_dir, "compare_base_global.png")
    plt.savefig(out, dpi=110, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--tau", type=float, default=0.35)
    p.add_argument("--out", default=None)
    main(p.parse_args())
