"""RAG paintings restricted to the region they were retrieved for: re-runs existing RAG cases with --added_for.
Same gallery, paintings, tau and clustering as the unrestricted run; only who may use a painting changes.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/restrict_run.py <orig|s12> <name prefix>..."""
import json
import os
import subprocess
import sys

F, N, G = "outputs/rag_s12_full", "outputs/rag_s12_new", "outputs/rag/bench_recolor_gate"
OUT = "outputs/rag_restrict"


def source(arm, n):
    """(unrestricted run, fallback run, retrieval record, scan) of a case."""
    k, new = n.split("_")[0], n[0] == "N"
    if arm == "s12":
        r = N if new else F
        return f"{r}/rag10/{n}", f"{r}/fallback/{n}", f"{r}/ret/{k}/{n}/gated.json", f"{r}/scan/{n}"
    if new:
        return f"{N}/orig/rag/{n}", f"{N}/orig/fallback/{n}", f"{N}/orig/ret/{k}/{n}/gated.json", f"{N}/orig/scan/{n}"
    return f"{G}/full/{n}", f"outputs/rag/bench/fallback/{n}", f"{G}/retrieval/{n}/retrieval.json", f"outputs/rag_scan/{n}"


def targets(arm, n, styles):
    """{content cluster: index of its painting in styles}"""
    out = {}
    for c in json.load(open(source(arm, n)[2]))["low_clusters"]:
        v = c.get("gated") if "gated" in c else c.get("chosen")
        if isinstance(v, dict):
            v = v.get("used_path") or v.get("path")
        i = [j for j, s in enumerate(styles) if v and os.path.basename(s) == os.path.basename(v)]
        if i and c["area"] >= 0.10:
            out[str(c["cluster"])] = i[0]
    return out


if __name__ == "__main__":
    arm = sys.argv[1]
    for n in sys.argv[2:]:
        o = f"{OUT}/{arm}/{n}"
        if os.path.isfile(o + "/result.png"):
            continue
        a = json.load(open(source(arm, n)[0] + "/args.json"))
        t = targets(arm, n, a["style_images"])
        os.makedirs(o, exist_ok=True)
        cmd = [sys.executable, "experiments/run_match_test.py", "--content_image", a["content_image"], "--style_images",
               *a["style_images"], "--output_folder", o, "--fb_tau", "0.35", "--fb_mode", "global", "--added_for", json.dumps(t)]
        assert a["fb_tau"] == 0.35 and a["c_ratio"] == 0.26 and a["seed"] == 42, a
        with open(o + "/log.txt", "w") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=dict(os.environ, STYLEGALLERY_S12=str(int(arm == "s12")))).returncode
        print("ok" if rc == 0 else "FAILED", o, t, flush=True)
