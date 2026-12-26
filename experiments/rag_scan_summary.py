"""Summarize the --match_only scan of RAG benchmark candidates (experiments/jobs_rag_candidates.txt).

Reads outputs/rag_scan/<name>/matches.json and prints / writes outputs/rag_scan/summary.md:
per run, the lowest-scoring cluster among clusters covering >= MIN_AREA of the image, and whether
the run passes the selection rule:
  A/B (hard):   some big cluster has match < TAU
  O (control):  every big cluster has match >= CTRL
Usage: python experiments/rag_scan_summary.py [root]
"""
import glob
import json
import os
import sys

TAU, CTRL, MIN_AREA = 0.35, 0.44, 0.10


def main(root):
    rows = []
    for mj in sorted(glob.glob(f"{root}/*/matches.json")):
        name = os.path.basename(os.path.dirname(mj))
        ms = json.load(open(mj))
        big = {k: v for k, v in ms.items() if v.get("area", 1.0) >= MIN_AREA}
        k, low = min(big.items(), key=lambda kv: kv[1]["similarity"])
        n_low = sum(v["similarity"] < TAU for v in big.values())
        low_area = sum(v.get("area", 0) for v in big.values() if v["similarity"] < TAU)
        if name[0] in "AB":
            ok = low["similarity"] < TAU
        else:
            ok = low["similarity"] >= CTRL
        rows.append((name, len(ms), len(big), k, low["similarity"], low.get("area", float("nan")),
                     os.path.splitext(low["style_image"])[0], n_low, low_area, ok))
    L = [f"# RAG candidate scan (tau={TAU}, control>={CTRL}, big cluster = area>={MIN_AREA})\n",
         "| run | #clusters (big) | lowest big cluster | match | area | matched to | #big<tau | area<tau | pass |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r[0]} | {r[1]} ({r[2]}) | c{r[3]} | {r[4]:.3f} | {r[5]:.2f} | {r[6]} | {r[7]} | {r[8]:.2f} | "
                 f"{'✅' if r[9] else '❌'} |")
    out = os.path.join(root, "summary.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/rag_scan")
