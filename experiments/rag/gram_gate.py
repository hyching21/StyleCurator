"""Gram gate on top of an existing RAG benchmark run: a verified painting is kept only if its VGG16 Gram distance to
the original gallery's mean Gram is within the gallery's own range (max distance of a gallery painting to that
mean). The painting that is actually added is measured (the recolored copy for a --recolor run), so after
recolouring the gate mainly checks texture / brush stroke. Single-painting galleries have no range -> rejected.

Writes a new benchmark root that reuses everything that does not change:
  <dst>/retrieval/<name>/retrieval.json   same as <src>, plus per-candidate "gate" and the re-chosen painting
  <dst>/retrieval/jobs_rag_{full,noverify}.txt
  <dst>/{base,fallback,noverify}/          copied from <src>
  <dst>/full/<name>/                       copied from <src> when the chosen paintings did not change
Then generate the rest with:  SKIP_RET=1 OUT=<dst> bash experiments/run_rag_bench.sh <gpus>

Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/gram_gate.py --src outputs/rag/bench_recolor \
           --dst outputs/rag/bench_recolor_gate [--factor 1.0]
"""
import argparse
import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from retrieve import GalleryGram  # noqa: E402
from eval_fallback import Gram  # noqa: E402

W = os.environ.get("WIKIART_DIR", "data/wikiart").rstrip("/") + "/"  # WikiArt root, see download_wikiart.py


def main(a):
    os.makedirs(os.path.join(a.dst, "retrieval"), exist_ok=True)
    for v in ["base", "fallback", "noverify"]:
        if not os.path.exists(os.path.join(a.dst, v)):
            shutil.copytree(os.path.join(a.src, v), os.path.join(a.dst, v))
    shutil.copy(os.path.join(a.src, "retrieval", "jobs_rag_noverify.txt"), os.path.join(a.dst, "retrieval"))
    old_full = {l.split()[0]: l.split() for l in open(os.path.join(a.src, "retrieval", "jobs_rag_full.txt")) if l.strip()}
    full_lines, n_rej, n_acc = [], 0, 0
    for f in sorted(glob.glob(os.path.join(a.src, "retrieval", "*", "retrieval.json"))):
        r = json.load(open(f))
        name, styles = r["name"], r["styles"]
        g = GalleryGram(styles) if any(c.get("chosen") for c in r["low_clusters"]) else None
        thr = None
        if g is not None and len(styles) > 1:
            thr = a.factor * max(Gram.dist(g.g.grams(g.load(s)), g.mean) for s in styles)
        r["gram_gate"] = {"threshold": thr, "factor": a.factor}
        old_chosen = [c.get("chosen") for c in r["low_clusters"]]
        for c in r["low_clusters"]:
            best = None
            for cand in c["candidates"]:
                if not cand.get("verify", {}).get("accepted"):
                    continue
                p = cand.get("used_path") or os.path.join(W, cand["path"])
                d = g.dist_to_gallery(p)
                ok = thr is not None and d <= thr
                cand["gate"] = {"gram_dist": d, "pass": ok}
                n_acc += 1
                n_rej += not ok
                if ok and (best is None or cand["verify"]["sim"] > best[1]):
                    best = (cand.get("used_path", cand["path"]), cand["verify"]["sim"])
            c["chosen_before_gate"] = c.get("chosen")
            c["chosen"] = best[0] if best else None
        od = os.path.join(a.dst, "retrieval", name)
        os.makedirs(od, exist_ok=True)
        json.dump(r, open(os.path.join(od, "retrieval.json"), "w"), indent=2)
        new_chosen = [c["chosen"] for c in r["low_clusters"]]
        add = list(dict.fromkeys(c if os.path.isabs(c) else os.path.join(W, c) for c in new_chosen if c))
        content = old_full[name][1] if name in old_full else r["content"]
        full_lines.append(" ".join([name, content] + styles + add))
        changed = new_chosen != old_chosen
        src_full = os.path.join(a.src, "full", name)
        if any(new_chosen) and not changed and os.path.isdir(src_full) and not os.path.exists(os.path.join(a.dst, "full", name)):
            shutil.copytree(src_full, os.path.join(a.dst, "full", name))
        thr_s = "none (single painting)" if thr is None else f"{thr:.2f}"
        print(f"{name:24s} thr {thr_s:>8}  before {sum(map(bool, old_chosen))} after {sum(map(bool, new_chosen))}"
              f"{'  (changed)' if changed else ''}", flush=True)
    open(os.path.join(a.dst, "retrieval", "jobs_rag_full.txt"), "w").write("\n".join(full_lines) + "\n")
    print(f"gate rejected {n_rej}/{n_acc} verified candidates")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="outputs/rag/bench_recolor")
    p.add_argument("--dst", default="outputs/rag/bench_recolor_gate")
    p.add_argument("--factor", type=float, default=1.0)
    main(p.parse_args())
