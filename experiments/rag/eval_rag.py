"""Evaluate the frozen RAG benchmark (experiments/jobs_rag.txt, outputs of experiments/run_rag_bench.sh).

Variants per run (folders under --root):
  base      original StyleGallery
  fallback  + global fallback for clusters < tau
  noverify  + CLIP top-1 painting per low cluster (no verification, no fallback)
  full      + verified painting(s) + fallback   (= fallback when nothing was accepted)
  oracle    the A gallery with its removed counterpart put back (only A02/A04/A05/A26)
Controls (C) have no cluster < tau, so every variant there is the base run.

Every style metric is measured against the ORIGINAL gallery of the job file (not the gallery with the added
painting), and the "wrong source" is the region the ORIGINAL matching picked (outputs/rag_scan).

Metrics (whole image):
  content_lpips ↓  LPIPS(result, content)
  content_ssim  ↑  SSIM(result, content), grayscale
  style_gram    ↓  VGG16 Gram distance(result, mean Gram of the original gallery)
  palette_dist  ↓  Lab mean/std distance(result, original gallery)    colour consistency with the gallery
Region metrics (low clusters: match < tau and area >= 0.10, mean over them):
  reg_lpips     ↓  LPIPS inside the region                    content of the hard region kept
  reg_gram      ↓  masked Gram distance(region, original gallery)  region still in the gallery's style
  reg_src_dist  ↑  Lab mean/std distance(region, the wrongly matched source region)  less copied from it
Writes <root>/rag_metrics.csv and <root>/rag_table.md
Usage: python experiments/rag/eval_rag.py [--root outputs/rag/bench]
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import lpips  # noqa: E402
import utils  # noqa: E402
from eval_fallback import DEV, Gram, lab_stats, load, ssim, up  # noqa: E402

VARIANTS = ["base", "fallback", "noverify", "full", "oracle"]
ORACLE = {"A02_model2_RO_no005": "O02_model2_RO_all", "A04_c0013_VGland": "O04_c0013_VGland+001",
          "A05_c0007_FA_no001": "O05_c0007_FA_all", "A26_model2_FA_no001": "O26_model2_FA_all"}
KEYS = [("content_lpips", -1), ("content_ssim", 1), ("style_gram", -1), ("palette_dist", -1),
        ("reg_lpips", -1), ("reg_gram", -1), ("reg_src_dist", 1)]  # (name, +1 = higher is better)


def read_jobs(path):
    out = []
    for line in open(path):
        if line.strip() and not line.lstrip().startswith("#"):
            n, c, *s = line.split()
            files = []
            for x in s:
                files += sorted(glob.glob(x)) or [x]
            out.append((n, c, files))
    return out


def group(n):
    return n[0] if n[0] in "AB" else "C"


def result_path(root, n, v):
    if v == "oracle":
        return os.path.join(root, "base", ORACLE[n], "result.png") if n in ORACLE else None
    if group(n) == "C":
        return os.path.join(root, "base", n, "result.png")
    p = os.path.join(root, v, n, "result.png")
    if v == "full" and not os.path.isfile(p):  # nothing accepted -> identical to fallback
        p = os.path.join(root, "fallback", n, "result.png")
    return p


def main(a):
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
    gram = Gram(lp)
    rows, ret = [], {}
    jobs = [j for j in read_jobs(a.jobs) if j[0] not in ORACLE.values()]  # oracle refs are a variant, not runs
    for n, content, styles in jobs:
        con = load(content)
        gal = [load(s) for s in styles]
        g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])]
        full_mask = torch.ones(1, 1, 512, 512, device=DEV)
        pal_gal = torch.stack([lab_stats(s, full_mask) for s in gal]).mean(0)
        scan = os.path.join(a.scan, n)
        matches = json.load(open(os.path.join(scan, "matches.json")))
        lab = np.load(os.path.join(scan, "clusters.npy")).reshape(64, 64)
        low = [(int(k), m) for k, m in matches.items() if m["similarity"] < a.tau and m.get("area", 1) >= a.min_area]
        # retrieval summary
        rj = os.path.join(a.root, "retrieval", n, "retrieval.json")
        if os.path.isfile(rj):
            r = json.load(open(rj))
            for c in r["low_clusters"]:
                acc = [x["verify"]["sim"] for x in c["candidates"] if x.get("verify", {}).get("accepted")]
                ret.setdefault(n, []).append((c["cluster"], c["old_sim"], max(acc) if acc else None,
                                              c["candidates"][0].get("verify", {}).get("sim") if c["candidates"] else None))
        for v in VARIANTS:
            p = result_path(a.root, n, v)
            if not p or not os.path.isfile(p):
                continue
            res = load(p)
            with torch.no_grad():
                lp_map = lp(res * 2 - 1, con * 2 - 1)
            row = dict(name=n, group=group(n), variant=v, content_lpips=float(lp_map.mean()),
                       content_ssim=ssim(res, con), style_gram=Gram.dist(gram.grams(res), g_gal),
                       palette_dist=float((lab_stats(res, full_mask) - pal_gal).norm()))
            rl, rg, rs = [], [], []
            for cid, m in low:
                cm = up(lab == cid)
                if cm.sum() < 256:
                    continue
                rl.append(float((lp_map * cm).sum() / cm.sum()))
                rg.append(Gram.dist(gram.grams(res, cm), g_gal))
                src = styles[m["style_dict_index"]]
                s_mask = torch.load(utils.get_route(src), weights_only=False)["mask"].cpu().numpy().reshape(64, 64)
                rs_, ss_ = lab_stats(res, cm), lab_stats(load(src), up(s_mask == m["style_cluster"]))
                if rs_ is not None and ss_ is not None:
                    rs.append(float((rs_ - ss_).norm()))
            nan = float("nan")
            row.update(reg_lpips=np.mean(rl) if rl else nan, reg_gram=np.mean(rg) if rg else nan,
                       reg_src_dist=np.mean(rs) if rs else nan)
            rows.append(row)
            print(f"{n:24s} {v:9s} " + " ".join(f"{k}={row[k]:.3f}" for k, _ in KEYS), flush=True)

    with open(os.path.join(a.root, "rag_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "group", "variant"] + [k for k, _ in KEYS])
        w.writeheader()
        w.writerows(rows)
    write_table(a, rows, ret)


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def write_table(a, rows, ret):
    from scipy.stats import wilcoxon
    M = {(r["name"], r["variant"]): r for r in rows}
    names = sorted({r["name"] for r in rows}, key=lambda n: (group(n), n))
    L = ["# RAG benchmark — quantitative summary\n",
         "Style metrics are measured against the **original** gallery (without the added painting). "
         "Region metrics use the clusters that scored < 0.35 (area ≥ 10%) in the original matching.\n",
         "| metric | meaning | better |", "|---|---|---|",
         "| content_lpips | LPIPS(result, content), whole image | ↓ |",
         "| content_ssim | SSIM(result, content), grayscale | ↑ |",
         "| style_gram | VGG16 Gram distance to the original gallery | ↓ |",
         "| palette_dist | Lab mean/std distance to the original gallery (colour consistency) | ↓ |",
         "| reg_lpips | LPIPS inside the hard region (its content kept) | ↓ |",
         "| reg_gram | Gram distance of the hard region to the original gallery | ↓ |",
         "| reg_src_dist | Lab distance of the hard region to the wrongly matched source region | ↑ |\n",
         "Variants: `base` original · `fallback` global fallback (τ=0.35) · `noverify` + CLIP top-1 painting · "
         "`full` + verified painting(s) + fallback · `oracle` gallery with its removed counterpart (A02/A04/A05/A26 only)\n"]

    L += ["## Retrieval\n", "| run | cluster | match before | best accepted | top-1 (no verify) |", "|---|---|---|---|---|"]
    for n in names:
        for cid, old, acc, top1 in ret.get(n, []):
            L.append(f"| {n} | c{cid} | {old:.2f} | {fmt(acc, 2) if acc else '✗ none → fallback'} | {fmt(top1, 2)} |")
    for g in "AB":
        cl = [x for n in names if group(n) == g for x in ret.get(n, [])]
        if cl:
            L.append(f"\n**{g}**: {sum(x[2] is not None for x in cl)}/{len(cl)} low clusters got a verified painting; "
                     f"runs with ≥1 accepted: {sum(any(x[2] for x in ret.get(n, [])) for n in names if group(n) == g)}/"
                     f"{sum(group(n) == g for n in names)}")

    L += ["\n## Mean per group\n", "| group | variant | n | " + " | ".join(k for k, _ in KEYS) + " |",
          "|---|---|---|" + "---|" * len(KEYS)]
    for g in "ABC":
        for v in VARIANTS:
            rs = [M[(n, v)] for n in names if group(n) == g and (n, v) in M]
            if not rs or (g == "C" and v != "base"):
                continue
            cells = [fmt(np.nanmean([r[k] for r in rs]) if any(not np.isnan(r[k]) for r in rs) else float("nan"))
                     for k, _ in KEYS]
            L.append(f"| {g} | {v} | {len(rs)} | " + " | ".join(cells) + " |")

    L += ["\n## Paired comparison (A and B separately)\n",
          "Δ = mean(variant − reference); wins = runs where the variant is better; p = Wilcoxon signed-rank.\n"]
    for g in "AB":
        for v, ref in [("fallback", "base"), ("noverify", "base"), ("full", "base"), ("full", "fallback"),
                       ("full", "noverify"), ("oracle", "base"), ("full", "oracle")]:
            ns = [n for n in names if group(n) == g and (n, v) in M and (n, ref) in M]
            if len(ns) < 2:
                continue
            cells = []
            for k, sign in KEYS:
                d = np.array([M[(n, v)][k] - M[(n, ref)][k] for n in ns])
                d = d[~np.isnan(d)]
                if len(d) == 0:
                    cells.append("—")
                    continue
                wins = int((sign * d > 0).sum())
                try:
                    p = wilcoxon(d).pvalue if np.any(d != 0) and len(d) >= 5 else float("nan")
                except ValueError:
                    p = float("nan")
                cells.append(f"{d.mean():+.3f} ({wins}/{len(d)}{', p=' + fmt(p, 2) if not np.isnan(p) else ''})")
            L.append(f"\n**{g}: {v} vs {ref}** (n={len(ns)})\n\n| " + " | ".join(k for k, _ in KEYS) + " |\n|"
                     + "---|" * len(KEYS) + "\n| " + " | ".join(cells) + " |")

    L += ["\n## Per run\n", "| run | variant | " + " | ".join(k for k, _ in KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    for n in names:
        for v in VARIANTS:
            if (n, v) in M and not (group(n) == "C" and v != "base"):
                L.append(f"| {n} | {v} | " + " | ".join(fmt(M[(n, v)][k]) for k, _ in KEYS) + " |")
    out = os.path.join(a.root, "rag_table.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/rag/bench")
    p.add_argument("--jobs", default="experiments/jobs_rag.txt")
    p.add_argument("--scan", default="outputs/rag_scan")
    p.add_argument("--tau", type=float, default=0.35)
    p.add_argument("--min_area", type=float, default=0.10)
    main(p.parse_args())
