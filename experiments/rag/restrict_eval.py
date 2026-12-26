"""Metrics, match check and sheet for restrict_run.py (restricted vs unrestricted RAG vs fallback).
regT = the regions a painting was retrieved for; regK = the other regions.
keep_lpips / keep_gram: distance of regK to the fallback result (how much RAG changed what it should not touch).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/restrict_eval.py"""
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, lab_stats, load, lpips, ssim, up  # noqa: E402
from restrict_run import F, N, OUT, source, targets  # noqa: E402

RUNS = {arm: sorted(os.listdir(f"{OUT}/{arm}")) for arm in ("orig", "s12")}  # cases with an added painting
CASES = sorted(set(RUNS["orig"] + RUNS["s12"]))
KEYS = ["content_lpips", "content_ssim", "style_gram", "palette_dist", "regT_lpips", "regT_gram", "regK_gram", "keep_lpips"]
lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
gram, rows = Gram(lp), []
T, font = 260, ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
sheet = Image.new("RGB", (T * 7, sum(map(len, RUNS.values())) * (T + 22) + 24), "white")
d = ImageDraw.Draw(sheet)
for j, t in enumerate(["content", "region with painting", "added painting(s)", "fallback", "RAG (as before)", "RAG restricted", ""]):
    d.text((j * T + 4, 5), t, fill="black", font=font)
y = 24
for n in CASES:
    for arm in [x for x in RUNS if n in RUNS[x]]:
        rag, fb, _, scan = source(arm, n)
        a = json.load(open(rag + "/args.json"))
        t = targets(arm, n, a["style_images"])
        runs = {"fallback": fb, "rag": rag, "restricted": f"{OUT}/{arm}/{n}"}
        sc, mr = json.load(open(scan + "/matches.json")), json.load(open(runs["restricted"] + "/matches.json"))
        print(f"{arm} {n}: " + ", ".join(f"c{c} {'TARGET ' if c in t else ''}{sc[c]['similarity']:.2f}/{sc[c]['style_image']}->"
                                         f"{mr[c]['similarity']:.2f}/{mr[c]['style_image']}{' FB' if mr[c]['fallback'] else ''}" for c in mr))
        lab = np.load(scan + "/clusters.npy").reshape(64, 64)
        assert np.array_equal(lab, np.load(runs["restricted"] + "/clusters.npy").reshape(64, 64))
        mT = np.isin(lab, [int(c) for c in t])
        regs = {"regT": up(mT), "regK": up(~mT)}
        added = set(t.values())
        gal = [load(s) for i, s in enumerate(a["style_images"]) if i not in added]
        g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])]
        full = torch.ones(1, 1, 512, 512, device=DEV)
        pal = torch.stack([lab_stats(s, full) for s in gal]).mean(0)
        con, ref = load(a["content_image"]), load(fb + "/result.png")
        for v, p in runs.items():
            res = load(p + "/result.png")
            with torch.no_grad():
                lm, lk = lp(res * 2 - 1, con * 2 - 1), lp(res * 2 - 1, ref * 2 - 1)
            rows.append(dict(
                clusters=arm, name=n, arm=v, content_lpips=float(lm.mean()), content_ssim=ssim(res, con),
                style_gram=Gram.dist(gram.grams(res), g_gal), palette_dist=float((lab_stats(res, full) - pal).norm()),
                regT_lpips=float((lm * regs["regT"]).sum() / regs["regT"].sum()),
                regT_gram=Gram.dist(gram.grams(res, regs["regT"]), g_gal), regK_gram=Gram.dist(gram.grams(res, regs["regK"]), g_gal),
                keep_lpips=float((lk * regs["regK"]).sum() / regs["regK"].sum())))
        im = lambda p: Image.open(p).convert("RGB").resize((T - 4, T - 4))  # noqa: E731
        c = im(a["content_image"])
        m = Image.fromarray(mT.astype(np.uint8) * 255).resize(c.size, Image.NEAREST)
        cells = [c, Image.composite(c, Image.new("RGB", c.size, "black"), m), None] + [im(p + "/result.png") for p in runs.values()]
        for j, x in enumerate(cells):
            if x:
                sheet.paste(x, (j * T + 2, y))
        w = (T - 4) // len(added)
        for j, i in enumerate(sorted(added)):
            sheet.paste(im(a["style_images"][i]).resize((w, w)), (2 * T + 2 + j * w, y))
        sheet.paste(im(a["style_images"][0]), (6 * T + 2, y))
        d.text((4, y + T), f"{n}  [{arm} clusters]", fill="black", font=font)
        d.text((6 * T + 4, y + T), f"gallery example (1 of {len(gal)})", fill="gray", font=font)
        y += T + 22
sheet.save(f"{OUT}/sheet.png")
with open(f"{OUT}/metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def wil(x):
    return wilcoxon(x).pvalue if np.any(x) else 1.0


L, MAIN = [], KEYS[:4]
new = {(r["clusters"], r["name"], r["arm"]): r for r in rows}
for root, title in ((F, "23 cases"), (N, "8 new cases")):  # cases without an added painting = fallback in every RAG arm
    old = {(r["arm"], r["name"]): {k: float(r[k]) for k in MAIN} for r in csv.DictReader(open(root + "/metrics.csv"))}
    names = sorted({n for _, n in old})
    for arm in RUNS:
        val = {v: {n: new.get((arm, n, v)) or old[f"{arm}_fallback", n] for n in names} for v in ("fallback", "rag", "restricted")}
        val = {"base": {n: old[f"{arm}_base", n] for n in names}, **val}
        for n in names:  # same numbers as the earlier evaluation
            if (arm, n, "rag") in new:
                assert abs(new[arm, n, "rag"]["style_gram"] - old[{"orig": "orig_rag", "s12": "s12_rag10"}[arm], n]["style_gram"]) < 1e-3, n
        L += [f"\n## {title}, {arm} clusters ({sum((arm, n, 'rag') in new for n in names)} with a painting)",
              "| arm | " + " | ".join(MAIN) + " |", "|---" * 5 + "|"]
        L += [f"| {v} | " + " | ".join(f"{np.mean([val[v][n][k] for n in names]):.3f}" for k in MAIN) + " |" for v in val]
for arm in RUNS:
    L += [f"\n## {arm} clusters, the {len(RUNS[arm])} cases with a painting", "| arm | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    g = {v: {k: np.array([new[arm, n, v][k] for n in RUNS[arm]]) for k in KEYS} for v in ("fallback", "rag", "restricted")}
    L += [f"| {v} | " + " | ".join(f"{g[v][k].mean():.3f}" for k in KEYS) + " |" for v in g]
    for v in ("rag", "fallback"):
        c = []
        for k in KEYS:
            x = (g["restricted"][k] - g[v][k]) * (-1 if k == "content_ssim" else 1)
            c.append(f"{int((x < 0).sum())}/{len(x)} p={wil(x):.3f}")
        L.append(f"| restricted better than {v} | " + " | ".join(c) + " |")
for arm in RUNS:
    for n in RUNS[arm]:
        L += [f"\n## {arm} clusters, {n}", "| arm | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
        L += [f"| {v} | " + " | ".join(f"{new[arm, n, v][k]:.3f}" for k in KEYS) + " |" for v in ("fallback", "rag", "restricted")]
open(f"{OUT}/table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
