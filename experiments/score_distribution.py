"""Can the match similarity detect forced (semantically wrong) matches?

Collects every content cluster's best-match similarity from earlier runs and labels it with a
RUN-LEVEL weak label chosen by experiment design:
  no_counterpart : the gallery was picked to contain nothing semantically matching the content
  has_counterpart: the gallery contains a semantically matching image (and the method picked it)
Runs whose label is ambiguous are excluded. Labels are per run, not hand-checked per cluster,
so treat the numbers as a first estimate (see LABELS below to edit).

Outputs: <out>/score_distribution.png, <out>/score_labels.csv, AUROC and best threshold (stdout).
"""
import os
import json
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NO, YES = "no_counterpart", "has_counterpart"
LABELS = {
    # --- no semantic counterpart in the gallery (by design) ---
    "match_test/c0004_PA009": NO,            # sky/clouds vs pig
    "match_test/c0005_PA001": NO,            # portrait vs mountain landscape
    "match_test/c0005_PA004": NO,            # portrait vs grassland
    "match_test/c0007_CN_nomatch": NO,       # man vs mountains/buildings/grapes/bamboo
    "match_test/c0007_AB_nomatch": NO,
    "match_test/c0007_AB_all": NO,           # abstract paintings, no people
    "match_test/c0010_AB_nomatch": NO,
    "match_test/c0010_CN_nomatch_strict": NO,  # elephant vs rock/grapes/bamboo
    "model/model_OilPainting_all": NO,       # portrait vs landscapes/ship/train
    "lineart/g2_linear_OilPainting_all": NO, # anime girl vs landscapes/ship/train
    # --- gallery has a semantic counterpart ---
    "match_test/c0004_PA001": YES,           # sky/clouds present
    "match_test/c0004_PA004": YES,
    "match_test/c0004_PA_all": YES,
    "match_test/c0005_PA_all": YES,          # PA005 portrait
    "match_test/c0007_CN_all": YES,          # CN001 portrait
    "match_test/c0010_CN_all": YES,          # tiger / landscape
    "model/model_LineDrawing_all": YES,      # LD003 face sketch
    "lineart/g1_LD003_AS001": YES,
    "lineart/g1_LD003_faces": YES,
    "lineart/g1_linear_TD001": YES,
    "lineart/g1_linear_anime": YES,
    "lineart/g1_linear_Monet_all": YES,      # portrait (Renoir) in the set
    "lineart/g2_LD004_TD006": YES,
    "lineart/g2_LD004_mountains": YES,
    # excluded as ambiguous: c0005_PA009 (pig face vs human face), c0010_CN_nomatch (CN003 has a
    # landscape), c0010_AB_all (AB004 looks like a landscape), g2_LD006_* (clustering failed on grid paper)
}


def auroc(pos, neg):
    """P(score_neg < score_pos) with ties = 0.5; here 'positive' = has_counterpart (higher score)."""
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main(a):
    rows = []
    for run, lab in LABELS.items():
        f = os.path.join(a.outputs, run, "matches.json")
        if not os.path.isfile(f):
            print("missing", f)
            continue
        for cid, m in json.load(open(f)).items():
            rows.append((run, cid, m["style_image"], m["similarity"], lab))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "score_labels.csv"), "w") as fh:
        fh.write("run,cluster,matched_style,similarity,label\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")

    yes = [r[3] for r in rows if r[4] == YES]
    no = [r[3] for r in rows if r[4] == NO]
    A = auroc(yes, no)
    # best threshold by balanced accuracy (predict "forced match" when score < t)
    cands = sorted(set(yes + no))
    best = max(((np.mean(np.array(no) < t) + np.mean(np.array(yes) >= t)) / 2, t) for t in cands)
    print(f"clusters: has_counterpart={len(yes)}  no_counterpart={len(no)}")
    print(f"has_counterpart  mean={np.mean(yes):.3f} median={np.median(yes):.3f} range=[{min(yes):.2f},{max(yes):.2f}]")
    print(f"no_counterpart   mean={np.mean(no):.3f} median={np.median(no):.3f} range=[{min(no):.2f},{max(no):.2f}]")
    print(f"AUROC (score separates the two groups) = {A:.3f}")
    print(f"best threshold (balanced acc) t={best[1]:.3f}  balanced acc={best[0]:.3f}")
    for t in (0.30, 0.35, 0.40):
        print(f"  t={t:.2f}: flags {np.mean(np.array(no) < t)*100:.0f}% of no_counterpart, "
              f"wrongly flags {np.mean(np.array(yes) < t)*100:.0f}% of has_counterpart")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(0, 1, 26)
    ax.hist(yes, bins=bins, alpha=0.65, label=f"has counterpart (n={len(yes)})", color="#2a7ab9")
    ax.hist(no, bins=bins, alpha=0.65, label=f"no counterpart (n={len(no)})", color="#d9822b")
    ax.axvline(a.tau, color="k", ls="--", lw=1)
    ax.text(a.tau + 0.01, ax.get_ylim()[1] * 0.92, f"τ={a.tau}", fontsize=9)
    ax.set_xlabel("best-match similarity of a content cluster")
    ax.set_ylabel("# content clusters")
    ax.set_title(f"Match score vs. whether the gallery has a semantic counterpart (AUROC={A:.3f})", fontsize=10)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "score_distribution.png"), dpi=150)
    print("saved", os.path.join(a.out, "score_distribution.png"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--out", default="outputs/fallback")
    p.add_argument("--tau", type=float, default=0.35)
    main(p.parse_args())
