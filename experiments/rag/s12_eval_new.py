"""Metrics and sheet for the validation set of "S12 + RAG, area >= 0.10, no cluster cap" (outputs/rag_s12_new).
Besides the metrics of s12_eval.py: held_gram = masked Gram distance between the low-match region of the result and
the painting that was deliberately removed from the gallery (heldout.txt). No method sees that painting, except the
oracle arm, whose gallery contains it.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/s12_eval_new.py [root]"""
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, lab_stats, load, lpips, read_jobs, ssim, up  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/rag_s12_new"
ARMS = [("orig_base", "orig/base"), ("orig_fallback", "orig/fallback"), ("orig_rag", "orig/rag"), ("s12_base", "base"),
        ("s12_fallback", "fallback"), ("s12_rag10", "rag10"), ("s12_oracle", "oracle")]
KEYS = ["content_lpips", "content_ssim", "style_gram", "palette_dist", "reg_lpips", "reg_gram", "held_gram"]


def path(arm, n):
    d = dict(ARMS)[arm]
    p = f"{root}/{d}/{n}/result.png"
    if os.path.isfile(p):
        return p, ""
    if "rag" in arm:  # allowed only when no painting was added
        jobs = f"{root}/orig/jobs_rag.txt" if arm == "orig_rag" else f"{root}/jobs_rag10.txt"
        assert not any(l.split()[:1] == [n] for l in open(jobs)), f"missing generation {p}"
        return f"{root}/{d.replace('rag10', 'fallback').replace('/rag', '/fallback')}/{n}/result.png", "= fallback"
    assert arm == "s12_oracle", p
    return None, ""


def low(scan, n):  # union-free list of low clusters, area >= 0.10
    m = json.load(open(f"{scan}/{n}/matches.json"))
    lab = np.load(f"{scan}/{n}/clusters.npy").reshape(64, 64)
    return [lab == int(k) for k, v in m.items() if v["similarity"] < 0.35 and v["area"] >= 0.10]


lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
gram, rows = Gram(lp), []
jobs = read_jobs(f"{root}/jobs.txt")
held = {l.split()[0]: l.split()[1:] for l in open(f"{root}/heldout.txt")}
for n, content, styles in jobs:
    con, gal = load(content), [load(s) for s in styles]
    g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])]
    g_held = [gram.grams(load(s)) for s in held.get(n, [])]
    full = torch.ones(1, 1, 512, 512, device=DEV)
    pal = torch.stack([lab_stats(s, full) for s in gal]).mean(0)
    ms = [up(r) for r in low(f"{root}/scan", n)]  # same regions (S12 low clusters) for every arm
    for arm, _ in ARMS:
        p, _n = path(arm, n)
        if p is None:
            continue
        res = load(p)
        with torch.no_grad():
            lm = lp(res * 2 - 1, con * 2 - 1)
        gr = [gram.grams(res, m) for m in ms]
        rows.append(dict(name=n, arm=arm, content_lpips=float(lm.mean()), content_ssim=ssim(res, con),
                         style_gram=Gram.dist(gram.grams(res), g_gal), palette_dist=float((lab_stats(res, full) - pal).norm()),
                         reg_lpips=np.mean([float((lm * m).sum() / m.sum()) for m in ms]) if ms else np.nan,
                         reg_gram=np.mean([Gram.dist(g, g_gal) for g in gr]) if ms else np.nan,
                         held_gram=np.mean([min(Gram.dist(g, h) for h in g_held) for g in gr]) if ms and g_held else np.nan))
with open(f"{root}/metrics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
v = {(r["arm"], r["name"]): r for r in rows}


def table(ns):
    L = ["| arm | " + " | ".join(KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    for a, _ in ARMS:
        if all((a, n) in v for n in ns):
            L.append(f"| {a} | " + " | ".join(f"{np.nanmean([v[a, n][k] for n in ns] or [np.nan]):.3f}" for k in KEYS) + " |")
    return L


names = [j[0] for j in jobs]
hn = [n for n in names if n in held]
L = [f"## all (n={len(names)})"] + table(names) + [f"\n## with a held-out counterpart (n={len(hn)})"] + table(hn)
for a, b in (("s12_rag10", "orig_rag"), ("s12_rag10", "s12_fallback"), ("s12_rag10", "orig_base"), ("orig_rag", "orig_fallback"), ("s12_base", "orig_base")):
    L += [f"\n### {a} vs {b} (Wilcoxon, uncorrected)", "| metric | mean diff | better | p |", "|---|---|---|---|"]
    for k in KEYS:
        x = np.array([v[a, n][k] - v[b, n][k] for n in names])
        x = x[~np.isnan(x)]
        good = (x > 0) if k == "content_ssim" else (x < 0)
        L.append(f"| {k} | {x.mean():+.3f} | {int(good.sum())}/{len(x)} | {wilcoxon(x).pvalue if x.any() else 1:.3f} |")
for n in names:
    L += [f"\n## {n}"] + table([n])
open(f"{root}/table.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

T, f = 240, ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
heads = ["content", "held-out", "original", "orig + fallback", "orig + RAG", "S12 only", "S12 + fallback", "S12 + RAG >=10% no cap", "oracle (held-out back)", "paintings added by S12+RAG"]
sh = Image.new("RGB", (T * len(heads), 24 + len(jobs) * (T + 20)), "white")
d = ImageDraw.Draw(sh)
added = {l.split()[0]: [x for x in l.split()[2:] if "recolored" in x] for l in open(f"{root}/jobs_rag10.txt") if l.strip()}
for j, t in enumerate(heads):
    d.text((j * T + 4, 5), t, fill="black", font=f)
for i, (n, content, _) in enumerate(jobs):
    y = 24 + i * (T + 20)
    cells = [([content], ""), (held.get(n, []), "")]
    cells += [([p] if p else [], t) for p, t in (path(a, n) for a, _ in ARMS)] + [(added.get(n, []), "")]
    for j, (ps, t) in enumerate(cells):
        for q, p in enumerate(ps):  # several pictures share the cell
            w = (T - 4) // len(ps)
            sh.paste(Image.open(p).convert("RGB").resize((w, w)), (j * T + 2 + q * w, y))
        d.text((j * T + 4, y + T), n if j == 0 else t, fill="black" if j == 0 else "gray", font=f)
sh.save(f"{root}/sheet.png")
