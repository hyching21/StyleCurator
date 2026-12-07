"""Summary tables for the harmonization experiments -> outputs/harmony/harmony_table.md

Reads outputs/harmony/harmony_metrics.csv (eval_harmony.py) and each run's matches.json.
Fallback variants (fb_*) only exist for composites where some cluster scored < tau; for the others the
fallback never triggers, so fb_* == the matching non-fallback run (same seed) and is filled from it.
"""
import csv
import json
import os
from collections import defaultdict

TAU = 0.35
VARIANTS = ["base_c0.26", "base_c0.18", "obj0.30_bg0.18", "obj0.40_bg0.18"]
FB_PAIRS = [("base_c0.26", "fb_c0.26"), ("obj0.30_bg0.18", "fb_obj0.30_bg0.18"), ("obj0.40_bg0.18", "fb_obj0.40_bg0.18")]
SHORT = {"base_c0.26": "c0.26", "base_c0.18": "c0.18", "obj0.30_bg0.18": "obj0.30", "obj0.40_bg0.18": "obj0.40",
         "fb_c0.26": "FB c0.26", "fb_obj0.30_bg0.18": "FB obj0.30", "fb_obj0.40_bg0.18": "FB obj0.40"}


def obj_match(name):
    ms = json.load(open(f"outputs/harmony/{name}__base_c0.26/matches.json"))
    m = ms[max(ms, key=int)]  # mask region = highest cluster id
    return os.path.splitext(m["style_image"])[0], m["similarity"], any(v["similarity"] < TAU for v in ms.values())


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    met = {}
    for r in csv.DictReader(open("outputs/harmony/harmony_metrics.csv")):
        met[(r["name"], r["variant"])] = (float(r["obj_lpips"]), float(r["obj_gram"]))
    names = sorted({n for n, _ in met})
    info = {n: obj_match(n) for n in names}
    names.sort(key=lambda n: -info[n][1])
    fb_names = [n for n in names if info[n][2]]
    for n in names:  # fallback never triggers -> identical to the non-fallback run
        for a, b in FB_PAIRS:
            if (n, b) not in met and not info[n][2] and (n, a) in met:
                met[(n, b)] = met[(n, a)]

    L = []
    L.append("# Painterly harmonization — quantitative summary\n")
    L.append("## Metrics\n")
    L.append("| metric | definition | better |")
    L.append("|---|---|---|")
    L.append("| **match** | similarity of the object cluster to its best style region (0.25·Transformer cos + 1.0·DINOv2 cos + 0.125·circle IoU); "
             "background clusters self-match their own painting (> 1) | higher = the gallery has a real counterpart |")
    L.append("| **obj_lpips** | LPIPS-VGG between the harmonized image and the input composite, averaged inside the object mask | "
             "**lower** = object identity / shape kept (0 = untouched) |")
    L.append("| **obj_gram** | VGG16 Gram-matrix distance (relu1–4) between the object region and the whole background painting | "
             "**lower** = object rendered in the painting's style (composite value = how photographic it started) |")
    L.append("\nThe two pull against each other: doing nothing gives obj_lpips 0 but a high obj_gram; erasing the object "
             "into the background gives a low obj_gram but a high obj_lpips. A good variant lowers obj_gram a lot while keeping obj_lpips "
             "moderate (~0.2–0.35).\n")
    L.append("Variants: `c0.26` original method (content weight 0.26 everywhere) · `c0.18` weaker content weight everywhere · "
             "`obj0.30` / `obj0.40` content weight 0.30 / 0.40 inside the object mask, 0.18 elsewhere · "
             f"`FB` = + fallback: clusters with match < {TAU} use the whole-gallery (global) style loss instead of the matched region.\n")

    # table 1: every composite, non-fallback variants
    L.append("## Table 1 — per composite (obj_lpips ↓ / obj_gram ↓)\n")
    L.append("| composite | object → matched region | match | composite gram | " + " | ".join(SHORT[v] for v in VARIANTS) + " |")
    L.append("|---|---|---|---|" + "---|" * len(VARIANTS))
    for n in names:
        src, s, _ = info[n]
        cells = []
        for v in VARIANTS:
            cells.append(f"{met[(n, v)][0]:.2f} / {met[(n, v)][1]:.1f}" if (n, v) in met else "—")
        L.append(f"| {n} | {src} | {s:.2f} | {met[(n, 'composite')][1]:.1f} | " + " | ".join(cells) + " |")

    # table 2: group means
    L.append(f"\n## Table 2 — mean by match score (obj_lpips ↓ / obj_gram ↓)\n")
    groups = [("match ≥ 0.44 (real counterpart)", [n for n in names if info[n][1] >= 0.44]),
              ("match < 0.37 (forced match)", [n for n in names if info[n][1] < 0.37]),
              ("all", names)]
    L.append("| group | n | " + " | ".join(SHORT[v] for v in VARIANTS) + " |")
    L.append("|---|---|" + "---|" * len(VARIANTS))
    for g, ns in groups:
        cells = []
        for v in VARIANTS:
            xs = [met[(n, v)] for n in ns if (n, v) in met]
            cells.append(f"{mean([x[0] for x in xs]):.3f} / {mean([x[1] for x in xs]):.2f}")
        L.append(f"| {g} | {len(ns)} | " + " | ".join(cells) + " |")

    # table 3: fallback on/off where it triggers
    L.append(f"\n## Table 3 — fallback off vs on (only the {len(fb_names)} composites where a cluster scored < {TAU})\n")
    L.append("| composite | match | " + " | ".join(f"{SHORT[a]} → {SHORT[b]}" for a, b in FB_PAIRS) + " |")
    L.append("|---|---|" + "---|" * len(FB_PAIRS))
    deltas = defaultdict(list)
    for n in fb_names:
        cells = []
        for a, b in FB_PAIRS:
            if (n, a) in met and (n, b) in met:
                (la, ga), (lb, gb) = met[(n, a)], met[(n, b)]
                deltas[(a, "l")].append(lb - la)
                deltas[(a, "g")].append(gb - ga)
                cells.append(f"{la:.2f}→{lb:.2f} / {ga:.1f}→{gb:.1f}")
            else:
                cells.append("—")
        L.append(f"| {n} | {info[n][1]:.2f} | " + " | ".join(cells) + " |")
    cells = []
    for a, _ in FB_PAIRS:
        dl, dg = deltas[(a, "l")], deltas[(a, "g")]
        cells.append(f"Δ {mean(dl):+.3f} / {mean(dg):+.2f}  (lpips↓ {sum(d < 0 for d in dl)}/{len(dl)}, gram↓ {sum(d < 0 for d in dg)}/{len(dg)})")
    L.append("| **mean Δ (FB − no FB)** | | " + " | ".join(cells) + " |")
    L.append("\nΔ < 0 is better for both numbers. Run-to-run noise (same settings, different run) was about ±0.05 obj_lpips.\n")

    out = "outputs/harmony/harmony_table.md"
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
