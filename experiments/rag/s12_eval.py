"""S12 clusters x RAG, step 3: metrics and comparison sheet. All arms are measured on the SAME regions:
  regO  low clusters (match < 0.35, area >= 0.10) of the original clustering
  regS  low clusters (match < 0.35, area >= 0.04) of the S12 clustering
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/s12_eval.py [root]"""
import csv
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, lab_stats, load, lpips, read_jobs, ssim, up  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/rag_s12"
B, G = "outputs/rag/bench", "outputs/rag/bench_recolor_gate"
ARMS = [("orig_base", "original clusters"), ("orig_fallback", "orig + fallback"), ("orig_rag", "orig + RAG"),
        ("s12_base", "S12 only"), ("s12_fallback", "S12 + fallback"), ("s12_rag", "S12 + RAG >=10% max 2"),
        ("s12_rag10", "S12 + RAG >=10% no cap"), ("s12_ragfine", "S12 + RAG (area>=4%)"), ("s12_fallback30", "S12 + fallback t.30"),
        ("s12_rag30", "S12 + RAG t.30"), ("s12_ragfine30", "S12 + RAG >=4% t.30")]
ARMS = [a for a in ARMS if a[0].startswith("orig") or os.path.isdir(f"{root}/{a[0].split('_')[1]}")]
KEYS = [("content_lpips", "↓"), ("content_ssim", "↑"), ("style_gram", "↓"), ("palette_dist", "↓"),
        ("regO_lpips", "↓"), ("regO_gram", "↓"), ("regS_lpips", "↓"), ("regS_gram", "↓")]


def result(arm, n):
    """(path, note); RAG arms without an added painting are the fallback run."""
    kind, v = arm.split("_")
    if kind == "orig":
        if v == "rag":
            p = f"{G}/full/{n}/result.png"
            return (p, "") if os.path.isfile(p) else (result("orig_fallback", n)[0], "= fallback")
        p = f"{B}/{v}/{n}/result.png"
        return (p, "") if os.path.isfile(p) else (f"{B}/base/{n}/result.png", "= base")  # controls: no low cluster
    p = f"{root}/{v}/{n}/result.png"
    if v.startswith("rag") and not os.path.isfile(p):
        has_job = any(l.split()[:1] == [n] for l in open(f"{root}/jobs_{v}.txt"))
        assert not has_job, f"missing generation {p}"
        return f"{root}/fallback{v[-2:] if v.endswith('30') else ''}/{n}/result.png", "= fallback"
    return p, ""


def low_regions(scan, n, min_area):
    m = json.load(open(f"{scan}/{n}/matches.json"))
    lab = np.load(f"{scan}/{n}/clusters.npy").reshape(64, 64)
    return [lab == int(k) for k, v in m.items() if v["similarity"] < 0.35 and v["area"] >= min_area]


def pairs(rows, a, b, names):
    from scipy.stats import wilcoxon
    v = {(r["arm"], r["name"]): r for r in rows}
    L = [f"\n### {a} vs {b} (n={len(names)})", "| metric | mean diff | wins | p |", "|---|---|---|---|"]
    for k, d in KEYS:
        x = np.array([v[a, n][k] - v[b, n][k] for n in names])
        x = x[~np.isnan(x)]
        p = wilcoxon(x).pvalue if np.any(x) else 1.0
        L.append(f"| {k}{d} | {x.mean():+.3f} | {int(((x < 0) if d == '↓' else (x > 0)).sum())}/{len(x)} | {p:.3f} |")
    return L


def main():
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
    gram, rows, jobs = Gram(lp), [], read_jobs(f"{root}/jobs.txt")
    for n, content, styles in jobs:
        con, gal = load(content), [load(s) for s in styles]
        g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in gal])]
        full = torch.ones(1, 1, 512, 512, device=DEV)
        pal = torch.stack([lab_stats(s, full) for s in gal]).mean(0)
        regs = {"regO": low_regions("outputs/rag_scan", n, 0.10), "regS": low_regions(f"{root}/scan", n, 0.04)}
        for arm, _ in ARMS:
            res = load(result(arm, n)[0])
            with torch.no_grad():
                lm = lp(res * 2 - 1, con * 2 - 1)
            row = dict(name=n, arm=arm, content_lpips=float(lm.mean()), content_ssim=ssim(res, con),
                       style_gram=Gram.dist(gram.grams(res), g_gal), palette_dist=float((lab_stats(res, full) - pal).norm()))
            for t, rs in regs.items():
                ms = [up(r) for r in rs]
                row[t + "_lpips"] = float(np.mean([float((lm * m).sum() / m.sum()) for m in ms])) if ms else np.nan
                row[t + "_gram"] = float(np.mean([Gram.dist(gram.grams(res, m), g_gal) for m in ms])) if ms else np.nan
            rows.append(row)
    with open(f"{root}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def table(names):
        val = {a: [np.nanmean([r[k] for r in rows if r["arm"] == a and r["name"] in names] or [np.nan]) for k, _ in KEYS] for a, _ in ARMS}
        L = ["| arm | " + " | ".join(k + d for k, d in KEYS) + " |", "|---" * (len(KEYS) + 1) + "|"]
        return L + [f"| {a} | " + " | ".join(f"{x:.3f}" for x in val[a]) + " |" for a, _ in ARMS]

    names = [j[0] for j in jobs]
    if len(names) <= 5:
        L = ["## mean of the cases whose clusters S12 changed (A11 excluded)"] + table([n for n in names if not n.startswith("A11")])
    else:
        added = {v: [l.split()[0] for l in open(f"{root}/jobs_{v}.txt") if l.strip()] for v in ("rag", "rag10", "ragfine") if os.path.isfile(f"{root}/jobs_{v}.txt")}
        either = [n for n in names if n in added["rag"] + added["ragfine"]]
        differ = [n for n in names if result("s12_rag", n)[0] != result("s12_ragfine", n)[0] and
                  not np.array_equal(np.asarray(Image.open(result("s12_rag", n)[0])), np.asarray(Image.open(result("s12_ragfine", n)[0])))]
        L = []
        for t, ns in [("all", names), ("A: style in WikiArt", [n for n in names if n[0] == "A"]),
                      ("B: style not in WikiArt", [n for n in names if n[0] == "B"]),
                      ("C: controls", [n for n in names if n[0] == "O"]),
                      ("S12 RAG or ragfine added a painting", either), ("rag and ragfine images differ", differ)]:
            L += [f"\n## {t} (n={len(ns)}): " + " ".join(n.split("_")[0] for n in ns)] + table(ns)
        L += ["\n## paired tests (Wilcoxon signed-rank, two-sided, uncorrected); wins = cases where the first arm is better"]
        for a, b, ns in [("s12_base", "orig_base", names), ("s12_fallback", "orig_fallback", names),
                         ("s12_rag", "orig_rag", [n for n in names if n[0] == "A"]), ("s12_rag", "s12_fallback", added["rag"]),
                         ("s12_ragfine", "s12_fallback", added["ragfine"]), ("s12_ragfine", "s12_rag", differ)] + ([
                         ("s12_rag10", "s12_fallback", added["rag10"]), ("s12_rag10", "orig_rag", [n for n in names if n[0] == "A"])]
                         if "rag10" in added else []):
            L += pairs(rows, a, b, ns)
    for n in names:
        L += [f"\n## {n}"] + table([n])
    open(f"{root}/table.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    T, f = 260, ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    sh = Image.new("RGB", (T * (len(ARMS) + 2), 24 + len(jobs) * (T + 20)), "white")
    d = ImageDraw.Draw(sh)
    for j, t in enumerate(["content", "S12 clusters"] + [x[1] for x in ARMS]):
        d.text((j * T + 4, 5), t, fill="black", font=f)
    import matplotlib
    cm = matplotlib.colormaps["tab10"]
    for i, (n, content, _) in enumerate(jobs):
        y = 24 + i * (T + 20)
        c = Image.open(content).convert("RGB").resize((T - 4, T - 4))
        lab = np.unique(np.load(f"{root}/scan/{n}/clusters.npy").reshape(64, 64), return_inverse=True)[1].reshape(64, 64)
        ov = Image.fromarray((cm(lab % 10)[..., :3] * 255).astype(np.uint8)).resize(c.size, Image.NEAREST)
        sh.paste(c, (2, y))
        sh.paste(Image.blend(c, ov, 0.6), (T + 2, y))
        d.text((4, y + T), n, fill="black", font=f)
        for j, (arm, _) in enumerate(ARMS):
            p, note = result(arm, n)
            sh.paste(Image.open(p).convert("RGB").resize(c.size), ((j + 2) * T + 2, y))
            d.text(((j + 2) * T + 4, y + T), note, fill="gray", font=f)
    sh.save(f"{root}/sheet.png")


if __name__ == "__main__":
    main()
