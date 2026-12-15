"""All metrics for all methods on the 23 benchmark cases and the 8 new ones -> outputs/rag_final/{metrics.csv,table.md}.
RAG arms (tau 0.35, area >= 0.10, recolor, Gram gate); a case without an added painting is its fallback result.
  orig_rag        at most 2 regions, painting usable everywhere        (the earlier RAG)
  orig_rag_r      at most 2 regions, painting only for its region
  orig_rag_final  no limit on regions, painting only for its region    (current default)
Every style metric compares with the user's gallery WITHOUT the added paintings.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/final_eval.py"""
import csv
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, lab_stats, load, lpips, read_jobs, ssim  # noqa: E402
from style_metrics import CSD, BlockStyle  # noqa: E402

F, N, B, G, R = "outputs/rag_s12_full", "outputs/rag_s12_new", "outputs/rag/bench", "outputs/rag/bench_recolor_gate", "outputs/rag_restrict"
OUT = "outputs/rag_final"
KEYS = [("content_lpips", -1), ("content_ssim", 1), ("style_gram", -1), ("palette_dist", -1),
        ("style_score", 1), ("block_gram", -1), ("csd_mean", 1), ("csd_max", 1)]
ARMS = ["orig_base", "orig_fallback", "orig_rag", "orig_rag_r", "orig_rag_final", "s12_base", "s12_fallback", "s12_rag", "s12_rag_r", "oracle"]


def path(arm, n):
    new = n[0] == "N"
    o, s = (f"{N}/orig", N) if new else (B, F)
    first = lambda *ps: next((p for p in ps if os.path.isfile(f"{p}/{n}/result.png")), None)  # noqa: E731
    fo, fs = [f"{o}/fallback", f"{o}/base"], [f"{s}/fallback"]  # controls have no fallback run: no low cluster
    rr = f"{R}/orig"
    d = {"orig_base": [f"{o}/base"], "orig_fallback": fo, "orig_rag": [f"{N}/orig/rag" if new else f"{G}/full"] + fo,
         "orig_rag_r": [rr] + fo, "orig_rag_final": ["outputs/rag_nocap/full" if n.startswith("A01") else rr] + fo,
         "s12_base": [f"{s}/base"], "s12_fallback": fs, "s12_rag": [f"{s}/rag10"] + fs, "s12_rag_r": [f"{R}/s12"] + fs,
         "oracle": [f"{N}/oracle"] if new else []}[arm]
    p = first(*d)
    return p and f"{p}/{n}/result.png"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
    gram, bs, csd, rows, cache = Gram(lp), BlockStyle(lp), CSD(), [], {}
    full = torch.ones(1, 1, 512, 512, device=DEV)
    for n, content, styles in read_jobs(f"{F}/jobs.txt") + read_jobs(f"{N}/jobs.txt"):
        con, gal = load(content), [load(s) for s in styles]
        g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])]
        pal = torch.stack([lab_stats(s, full) for s in gal]).mean(0)
        b_gal, e_gal = [bs.blocks(s) for s in gal], torch.stack([csd.emb(s) for s in styles])
        for arm in ARMS + ["content"]:
            p = content if arm == "content" else path(arm, n)
            if p is None:
                assert arm == "oracle", (arm, n)
                continue
            if (n, p) not in cache:
                res = load(p)
                with torch.no_grad():
                    lm = float(lp(res * 2 - 1, con * 2 - 1).mean())
                ss, bg = bs.score(bs.blocks(res), b_gal)
                c = e_gal @ csd.emb(p)
                cache[n, p] = dict(content_lpips=lm, content_ssim=ssim(res, con), style_gram=Gram.dist(gram.grams(res), g_gal),
                                   palette_dist=float((lab_stats(res, full) - pal).norm()), style_score=ss, block_gram=bg,
                                   csd_mean=float(c.mean()), csd_max=float(c.max()))
            rows.append(dict(name=n, arm=arm, path=p, **cache[n, p]))
    with open(f"{OUT}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v = {(r["arm"], r["name"]): r for r in rows}
    names = list(dict.fromkeys(r["name"] for r in rows))
    added = [n for n in names if v["orig_rag_final", n]["path"] != v["orig_fallback", n]["path"]]
    head = ["| arm | " + " | ".join(k + "↓↑"[s > 0] for k, s in KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    L = []
    for t, ns in (("23 cases", [n for n in names if n[0] != "N"]), ("A: style in WikiArt", [n for n in names if n[0] == "A"]),
                  ("B: style not in WikiArt", [n for n in names if n[0] == "B"]), ("8 new cases", [n for n in names if n[0] == "N"]),
                  ("new cases with an oracle", [n for n in names if ("oracle", n) in v]),
                  ("orig RAG added a painting", added)):
        L += [f"\n## {t} (n={len(ns)}): " + " ".join(n.split("_")[0] for n in ns)] + head
        for a in ["content"] + ARMS:
            if all((a, n) in v for n in ns):
                L.append(f"| {a} | " + " | ".join(f"{np.mean([v[a, n][k] for n in ns]):.3f}" for k, _ in KEYS) + " |")
    L += ["\n## paired tests over all 31 cases (Wilcoxon, two-sided, uncorrected): first arm better / cases that differ, p"] + head
    for a, b in (("orig_rag_final", "orig_fallback"), ("orig_rag_final", "orig_rag"), ("orig_rag_final", "orig_base"),
                 ("orig_rag_final", "s12_rag_r"), ("orig_rag", "orig_fallback"), ("orig_fallback", "orig_base"),
                 ("s12_base", "orig_base"), ("s12_rag_r", "s12_fallback")):
        c = []
        for k, s in KEYS:
            x = np.array([s * (v[a, n][k] - v[b, n][k]) for n in names])
            x = x[x != 0]
            c.append(f"{int((x > 0).sum())}/{len(x)} p={wilcoxon(x).pvalue:.3f}")
        L.append(f"| {a} vs {b} | " + " | ".join(c) + " |")
    for n in added:
        L += [f"\n## {n}"] + head
        L += [f"| {a} | " + " | ".join(f"{v[a, n][k]:.3f}" for k, _ in KEYS) + " |" for a in ["content"] + ARMS if (a, n) in v]
    open(f"{OUT}/table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
