"""S12 clusters x RAG, step 2: Gram gate (same rule as gram_gate.py) and job files for the generation.
Reads <root>/ret/*/<name>/retrieval.json (retrieve.py --recolor --verify on the S12 scan, min_area 0.04) and writes
<root>/jobs_<arm>.txt for three arms that share the same candidates:
  rag      same limits as the original benchmark: area >= 0.10, the 2 largest low clusters
  rag10    area >= 0.10, no limit on the number of clusters
  ragfine  every low cluster with area >= 0.04
Both are written for tau 0.35 (as retrieved) and tau 0.30 (suffix 30): the same scores, only re-thresholded.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/s12_prepare.py [root]"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gram_gate import Gram, GalleryGram  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "outputs/rag_s12"
lines = {a + t: [] for t in ("", "30") for a in ("rag", "rag10", "ragfine")}
for f in sorted(glob.glob(f"{root}/ret/*/*/retrieval.json")):
    r = json.load(open(f))
    styles = r["styles"]
    g = GalleryGram(styles)
    thr = max(Gram.dist(g.g.grams(g.load(s)), g.mean) for s in styles) if len(styles) > 1 else None
    for c in r["low_clusters"]:
        for cand in c["candidates"]:
            if cand["verify"]["matched_candidate"] and cand["verify"]["sim"] >= 0.30:
                d = g.dist_to_gallery(cand["used_path"])
                cand["gate"] = {"gram_dist": d, "pass": thr is not None and d <= thr}
    for t, tau in (("", 0.35), ("30", 0.30)):
        low = [c for c in r["low_clusters"] if c["old_sim"] < tau]  # sorted by area
        for c in low:
            ok = [x for x in c["candidates"] if "gate" in x and x["verify"]["sim"] >= tau]
            c["n_verified" + t] = len(ok)
            ok = [x for x in ok if x["gate"]["pass"]]
            best = max(ok, key=lambda x: x["verify"]["sim"]) if ok else None
            c["gated" + t], c["gated_sim" + t] = (best["used_path"], best["verify"]["sim"]) if best else (None, None)
        for arm, cs in (("rag", [c for c in low if c["area"] >= 0.10][:2]), ("rag10", [c for c in low if c["area"] >= 0.10]),
                        ("ragfine", low)):
            add = list(dict.fromkeys(c["gated" + t] for c in cs if c["gated" + t]))
            if add:
                lines[arm + t].append(" ".join([r["name"], r["content"]] + styles + add))
            print(f"{r['name']:22s} {arm + t:10s} queried {len(cs)}  verified {sum(c['n_verified' + t] > 0 for c in cs)}"
                  f"  after gate {sum(bool(c['gated' + t]) for c in cs)}  paintings added {len(add)}: "
                  + " ".join(f"c{c['cluster']}({c['old_sim']:.2f}->{c['gated_sim' + t]:.2f})" for c in cs if c["gated" + t]))
    json.dump(dict(r, gate_threshold=thr), open(f.replace("retrieval.json", "gated.json"), "w"), indent=2)
for arm, ls in lines.items():
    open(f"{root}/jobs_{arm}.txt", "w").write("\n".join(ls) + "\n")
