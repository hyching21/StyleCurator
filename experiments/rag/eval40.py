"""40 hard cases (no controls): original StyleGallery vs restricted RAG (no region cap), plus any extra arm folders.
Cases: 19 A/B from outputs/rag_s12_full/jobs.txt, 8 N from outputs/rag_s12_new/jobs.txt, 13 new from outputs/rag40/jobs_new.txt.
  orig_base  original StyleGallery (original clustering)
  rag        restricted RAG (recolor + verify + Gram gate); a case without an accepted painting = its fallback result
  <extra>    --extra name=folder : <folder>/<case>/result.png (e.g. refgen=outputs/refgen)
Metrics for the 27 old cases are reused from outputs/rag_final/metrics.csv (same code); new results are computed.
Every style metric compares with the user's gallery only.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/eval40.py [--extra refgen=outputs/refgen]"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, lab_stats, load, lpips, read_jobs, ssim  # noqa: E402
from final_eval import KEYS, path as old_path  # noqa: E402
from style_metrics import CSD, BlockStyle  # noqa: E402

OUT, NEW = "outputs/rag40", "outputs/rag40"


def jobs():
    old = [j for j in read_jobs("outputs/rag_s12_full/jobs.txt") if j[0][0] in "AB"] + read_jobs("outputs/rag_s12_new/jobs.txt")
    return [(j, False) for j in old] + [(j, True) for j in read_jobs(f"{NEW}/jobs_new.txt")]


def path(arm, n, new, extra):
    if arm in extra:
        return f"{extra[arm]}/{n}/result.png"
    if not new:
        return old_path({"orig_base": "orig_base", "rag": "orig_rag_final"}[arm], n)
    d = ["full", "fallback"] if arm == "rag" else ["base"]
    return next((f"{NEW}/{x}/{n}/result.png" for x in d if os.path.isfile(f"{NEW}/{x}/{n}/result.png")), None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[])
    extra = dict(e.split("=", 1) for e in ap.parse_args().extra)
    arms = ["orig_base", "rag"] + list(extra)
    old = {(r["name"], r["path"]): r for r in csv.DictReader(open("outputs/rag_final/metrics.csv"))}
    lp = gram = bs = csd = None
    rows, missing = [], []
    full = torch.ones(1, 1, 512, 512, device=DEV)
    for (n, content, styles), new in jobs():
        gal_cache = None
        for arm in ["content"] + arms:
            p = content if arm == "content" else path(arm, n, new, extra)
            if not p or not os.path.isfile(p):
                missing.append((arm, n))
                continue
            if (n, p) in old:
                rows.append(dict(name=n, arm=arm, path=p, **{k: float(old[n, p][k]) for k, _ in KEYS}))
                continue
            if lp is None:
                lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
                gram, bs, csd = Gram(lp), BlockStyle(lp), CSD()
            if gal_cache is None:
                con, gal = load(content), [load(s) for s in styles]
                gal_cache = dict(con=con, g=[torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])],
                                 pal=torch.stack([lab_stats(s, full) for s in gal]).mean(0),
                                 b=[bs.blocks(s) for s in gal], e=torch.stack([csd.emb(s) for s in styles]))
            G, res = gal_cache, load(p)
            with torch.no_grad():
                lm = float(lp(res * 2 - 1, G["con"] * 2 - 1).mean())
            ss, bg = bs.score(bs.blocks(res), G["b"])
            c = G["e"] @ csd.emb(p)
            rows.append(dict(name=n, arm=arm, path=p, content_lpips=lm, content_ssim=ssim(res, G["con"]),
                             style_gram=Gram.dist(gram.grams(res), G["g"]), palette_dist=float((lab_stats(res, full) - G["pal"]).norm()),
                             style_score=ss, block_gram=bg, csd_mean=float(c.mean()), csd_max=float(c.max())))
    tag = "_".join(arms[2:]) or "base"
    with open(f"{OUT}/metrics_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v = {(r["arm"], r["name"]): r for r in rows}
    names = [j[0][0] for j in jobs()]
    full_names = [n for n in names if all((a, n) in v for a in arms)]
    added = [n for n in full_names if "/fallback/" not in v["rag", n]["path"]]
    head = ["| arm | " + " | ".join(k + "↓↑"[s > 0] for k, s in KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
    L = [f"# 40 hard cases: {len(full_names)} with every arm; missing: {missing or 'none'}"]
    for t, ns in ((f"all ({len(full_names)})", full_names), (f"RAG added a painting ({len(added)})", added),
                  (f"no painting, RAG = fallback ({len(full_names) - len(added)})", [n for n in full_names if n not in added])):
        L += [f"\n## {t}"] + head
        for a in ["content"] + arms:
            L.append(f"| {a} | " + " | ".join(f"{np.mean([v[a, n][k] for n in ns]):.3f}" for k, _ in KEYS) + " |")
    L += ["\n## paired tests over all cases (Wilcoxon, two-sided): first arm better / cases that differ, p"] + head
    pairs = [("rag", "orig_base")] + [(e, b) for e in extra for b in ("orig_base", "rag")]
    for a, b in pairs:
        c = []
        for k, s in KEYS:
            x = np.array([s * (v[a, n][k] - v[b, n][k]) for n in full_names])
            x = x[x != 0]
            c.append(f"{int((x > 0).sum())}/{len(x)} p={wilcoxon(x).pvalue:.3f}" if len(x) else "-")
        L.append(f"| {a} vs {b} | " + " | ".join(c) + " |")
    open(f"{OUT}/table_{tag}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
