"""RAG for hard matches: add an external WikiArt painting to the style gallery for content regions that the
gallery has no counterpart for.

For every job (a line of a job file: <name> <content> <styles...>) whose --match_only scan exists in --scan:
  1. low clusters   = content clusters with match < tau and area >= min_area (from matches.json / clusters.npy)
  2. query          semantic: CLIP embedding of the cluster's masked crop ("image" mode), or of the text
                      "a painting of a <label>" where <label> is CLIP zero-shot of the crop ("text" mode)
                    style:    mean CLIP embedding of the gallery paintings
                    pool:     WikiArt images whose `style` label matches the gallery category (STYLE_MAP);
                              no filter when the category has no WikiArt counterpart
                    score   = alpha * z(sem) + (1 - alpha) * z(style)   (z-scored over the pool)
  3. verify (--verify, GPU): add each top-k candidate to the gallery and rerun StyleGallery's own cluster
     matching; accept the candidate with the highest new similarity for that cluster if it is >= tau and the
     cluster is now matched to the candidate. Nothing accepted -> the cluster is left to the global fallback.

Outputs in --out:
  <name>/retrieval.json   everything above (candidates, scores, verification, chosen)
  <name>/retrieval.png    crop of each low cluster + its top-k candidates with scores
  jobs_rag_noverify.txt   gallery + top-1 candidate per low cluster (ablation: no verification)
  jobs_rag_full.txt       gallery + verified candidates (run it with --fb_tau 0.35 --fb_mode global so
                          clusters that are still < tau fall back to the global style loss, and with
                          --rag_dir <out> so a painting is only used by the cluster it was retrieved for)

Usage:
  python experiments/rag/retrieve.py --jobs experiments/jobs_rag.txt [--names REGEX] [--sem image|text]
                                      [--alpha 0.8] [--k 5] [--verify]
  (ranking alone runs on CPU; --verify needs a GPU with ~12 GB free, set CUDA_VISIBLE_DEVICES)
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_index import Clip  # noqa: E402

# gallery folder name -> WikiArt `style` labels used to filter the pool ([] = WikiArt has no such style)
STYLE_MAP = {
    "Monet": ["Impressionism"],
    "VanGogh": ["Post_Impressionism"],
    "Fauvism": ["Fauvism"],
    "Expressionism": ["Expressionism"],
    "Romanticism": ["Romanticism"],
    "Cubism": ["Cubism", "Analytical_Cubism", "Synthetic_Cubism"],
    "OilPainting": ["Realism", "Impressionism"],
    "AcamenicArt": ["Realism", "Romanticism"],
    "WaterColor": ["Impressionism", "Realism"],
    "Renaissance": ["Early_Renaissance", "High_Renaissance", "Northern_Renaissance", "Mannerism_Late_Renaissance"],
    "Surrealism": ["Symbolism"],
    "Abstract": ["Abstract_Expressionism", "Color_Field_Painting", "Action_painting"],
}
VOCAB = ["person", "man", "woman", "child", "face", "dog", "cat", "horse", "deer", "bear", "elephant", "bird",
         "cow", "flowers", "vase", "fruit", "table", "house", "building", "street", "car", "boat", "harbor",
         "sea", "lake", "river", "mountain", "tree", "forest", "field", "grass", "sky", "clouds", "road",
         "bridge", "church", "city", "garden", "rock", "wall"]


def read_jobs(path, regex):
    jobs = []
    for line in open(path):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, content, *styles = line.split()
        if regex and not re.search(regex, name):
            continue
        files = []
        for s in styles:
            files += sorted(glob.glob(s)) or [s]
        jobs.append((name, content, files))
    return jobs


def masked_crop(img, mask, pad=0.08, gray=True):
    ys, xs = np.where(mask)
    h, w = mask.shape
    py, px = int((ys.max() - ys.min()) * pad) + 4, int((xs.max() - xs.min()) * pad) + 4
    y0, y1 = max(ys.min() - py, 0), min(ys.max() + py + 1, h)
    x0, x1 = max(xs.min() - px, 0), min(xs.max() + px + 1, w)
    a = np.asarray(img).copy()
    if gray:
        a[~mask] = 127
    return Image.fromarray(a[y0:y1, x0:x1])


def used_path(cand, wikiart):
    """File that is actually added to the gallery: the recolored copy if --recolor, else the WikiArt image."""
    return cand.get("used_path") or os.path.join(wikiart, cand["path"])


def lab_pixels(path):
    import cv2
    im = np.asarray(Image.open(path).convert("RGB").resize((512, 512)), dtype=np.float32) / 255.0
    return cv2.cvtColor(im, cv2.COLOR_RGB2LAB).reshape(-1, 3)  # L 0..100, a/b ~ -127..127


def recolor(src, gallery_lab, out):
    """Reinhard colour transfer: match the painting's Lab mean/std (per channel) to the pooled gallery pixels."""
    import cv2
    im = np.asarray(Image.open(src).convert("RGB"), dtype=np.float32) / 255.0
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)
    mu_s, sd_s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    mu_g, sd_g = gallery_lab.mean(0), gallery_lab.std(0)
    lab = (lab - mu_s) / sd_s * sd_g + mu_g
    lab[..., 0] = np.clip(lab[..., 0], 0, 100)
    lab[..., 1:] = np.clip(lab[..., 1:], -127, 127)
    rgb = np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out, quality=95)
    return out


def zscore(x):
    return (x - x.mean()) / (x.std() + 1e-6)


class GalleryGram:
    """VGG16 Gram distance (same as the style_gram metric in eval_fallback.py) to the gallery's mean Gram."""
    _lp = None

    def __init__(self, styles):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "experiments"))
        import lpips
        from eval_fallback import Gram, load
        if GalleryGram._lp is None:
            GalleryGram._lp = lpips.LPIPS(net="vgg", verbose=False).eval()
        self.load, self.Gram = load, Gram
        self.g = Gram(GalleryGram._lp.to(_dev()))
        gs = [self.g.grams(load(s)) for s in styles]
        self.mean = [sum(layer) / len(gs) for layer in zip(*gs)]
        # how far the gallery's own paintings are from their mean = "in-style" reference
        self.spread = float(np.mean([Gram.dist(g, self.mean) for g in gs]))

    def dist_to_gallery(self, path):
        return self.Gram.dist(self.g.grams(self.load(path)), self.mean)


class StyleIndex:
    """Style-first pool from build_style_index.py's VGG16 channel mean/std (colour + texture, little content).

    Each dimension is z-scored over WikiArt and each VGG layer is weighted equally. d(x) = mean distance from x to
    the gallery's paintings; the gallery's own spread = for each member, its mean distance to the other members.
    A WikiArt painting is "in style" if d(x) <= sty_factor * max(member spread)."""

    def __init__(self, path):
        from build_style_index import VGGStats
        v = np.load(path).astype(np.float32)
        self.mu, self.sd = v.mean(0), v.std(0) + 1e-6
        dims = [64, 64, 128, 128, 256, 256, 512, 512]  # mean/std blocks of relu1_2..relu4_3
        self.w = np.concatenate([np.full(d, 1 / np.sqrt(2 * d)) for d in dims]).astype(np.float32)
        self.v = self.norm(v)
        self.vgg = VGGStats()

    def norm(self, v):
        return (v - self.mu) / self.sd * self.w

    def pool(self, styles, clip_emb, gal_clip, factor, n_max):
        g = self.norm(self.vgg.paths(styles))
        G = len(g)
        dg = np.linalg.norm(g[:, None] - g[None], axis=-1)
        spread = dg.sum(1) / max(G - 1, 1)
        # a single-painting gallery has no spread: keep only the n_max nearest paintings
        thr = factor * float(spread.max()) if G > 1 else float("inf")
        sq = (self.v ** 2).sum(1)[:, None] - 2 * self.v @ g.T + (g ** 2).sum(1)[None]
        d = np.sqrt(np.maximum(sq, 0)).mean(1)
        ok = np.where(d <= thr)[0]
        # drop the gallery paintings themselves (WikiArt contains many of them): CLIP cosine > 0.95
        ok = ok[(clip_emb[ok] @ gal_clip.T).max(1) <= 0.95]
        n_in = len(ok)
        ok = ok[np.argsort(d[ok])][:n_max]
        return ok, d[ok], {"threshold": thr if np.isfinite(thr) else None, "gallery_spread": spread.tolist(), "n_within": int(n_in),
                           "n_used": int(len(ok)), "d_min": float(d.min()), "d_median": float(np.median(d))}


def _dev():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Verifier:
    """StyleGallery's own cluster matching with an extra candidate painting in the gallery."""

    def __init__(self, model_name, steps):
        import torch
        from diffusers import DDIMScheduler
        root = os.path.dirname(os.path.dirname(HERE))
        sys.path.insert(0, root)
        sys.path.insert(0, os.path.join(root, "experiments"))
        from fallback_pipeline import FallbackStyleGallery
        self.torch = torch
        sch = DDIMScheduler.from_pretrained(model_name, subfolder="scheduler")
        self.pipe = FallbackStyleGallery.from_pretrained(model_name, scheduler=sch, safety_checker=None).to("cuda")
        self.pipe.configure_fallback(tau=None, mode="global", weight=0.3)
        self.pipe.extractor = self.pipe.unet
        self.steps = steps

    def match(self, content, styles):
        self.torch.manual_seed(42)
        with self.torch.no_grad():
            m, _, _ = self.pipe.cluster_match(content, styles, steps=self.steps, use_sam=False, use_depth=True)
        return {str(int(k)): (int(v["style_dict_index"]), float(v["similarity"])) for k, v in m.items()}


def font(sz):
    p = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(p, sz) if os.path.isfile(p) else ImageFont.load_default()


def sheet(res, wikiart, out):
    T, k = 180, max((len(c["candidates"]) for c in res["low_clusters"]), default=0)
    rows = res["low_clusters"]
    im = Image.new("RGB", (T * (k + 1) + 10, max(len(rows), 1) * (T + 62) + 4), "white")
    d, f = ImageDraw.Draw(im), font(12)
    for i, c in enumerate(rows):
        y = i * (T + 62)
        crop = Image.open(c["crop"]).convert("RGB")
        crop.thumbnail((T, T))
        im.paste(crop, (0, y))
        d.text((2, y + T + 2), f"c{c['cluster']} area {c['area']:.2f}\nmatch {c['old_sim']:.2f}"
               + (f" '{c['label']}'" if c.get("label") else ""), fill="black", font=f)
        for j, cand in enumerate(c["candidates"]):
            t = Image.open(used_path(cand, wikiart)).convert("RGB")
            t.thumbnail((T, T))
            x = (j + 1) * T + 10
            im.paste(t, (x, y))
            v = cand.get("verify")
            vs = "" if v is None else f"  ver {v['sim']:.2f}{'✓' if v['accepted'] else '✗'}"
            chosen = c.get("chosen") == cand["path"]
            d.text((x + 2, y + T + 2), f"{cand['style'][:20]}\n{cand['genre'][:20]}\n"
                   + (f"sem {cand['z_sem']:+.1f} gram {cand['gram_dist']:.1f}{vs}" if cand.get("gram_dist") is not None
                      else f"sem {cand['z_sem']:+.1f} sty {cand['z_sty']:+.1f}{vs}"),
                   fill="red" if chosen else "black", font=f)
    im.save(out)


def main(a):
    meta = list(csv.DictReader(open(os.path.join(a.wikiart, "meta.csv"))))
    emb = np.load(os.path.join(a.wikiart, a.index)).astype(np.float32)
    meta = meta[:len(emb)]  # index may cover only the first rows (testing)
    styles_arr = np.array([r["style"] for r in meta])
    clip = Clip(device=a.clip_device)
    vocab_emb = clip.texts([f"a photo of a {v}" for v in VOCAB]) if a.sem == "text" else None
    verifier = Verifier(a.model_name, a.noise_steps) if a.verify else None
    style = StyleIndex(os.path.join(a.wikiart, "vgg_stats.npy")) if a.order == "style_first" else None
    os.makedirs(a.out, exist_ok=True)
    jobs_nov, jobs_full = [], []

    for name, content, styles in read_jobs(a.jobs, a.names):
        scan = os.path.join(a.scan, name)
        if not os.path.isfile(os.path.join(scan, "clusters.npy")):
            print(f"skip {name}: no scan (run run_jobs.sh with --match_only first)")
            continue
        matches = json.load(open(os.path.join(scan, "matches.json")))
        lab = np.array(Image.fromarray(np.load(os.path.join(scan, "clusters.npy")).astype(np.int32))
                       .resize((512, 512), Image.NEAREST))
        img = Image.open(content).convert("RGB").resize((512, 512))
        low = sorted([(k, v) for k, v in matches.items() if v["similarity"] < a.tau and v.get("area", 1) >= a.min_area],
                     key=lambda kv: -kv[1].get("area", 0))[:a.max_clusters or None]

        cat = os.path.basename(os.path.dirname(styles[0]))
        allowed = STYLE_MAP.get(cat, [])
        gal_clip = clip.images([Image.open(s).convert("RGB") for s in styles])
        q_sty = gal_clip.mean(0)
        q_sty /= np.linalg.norm(q_sty)
        sty_info = None
        if a.order == "style_first":
            # stage 1 (style only): keep paintings whose VGG-stat distance to the gallery is within the gallery's own
            # spread; the WikiArt style label is not used. Stage 2 below ranks this pool by semantics only.
            pool, d_sty, sty_info = style.pool(styles, emb, gal_clip, a.sty_factor, a.n_sty)
            s_sty = -zscore(d_sty) if len(pool) else np.zeros(0)
        else:
            pool = np.where(np.isin(styles_arr, allowed))[0] if allowed and not a.no_style_filter else np.arange(len(meta))
            s_sty = zscore(emb[pool] @ q_sty)
        gram = GalleryGram(styles) if a.rerank == "gram" else None

        odir = os.path.join(a.out, name)
        os.makedirs(odir, exist_ok=True)
        res = {"name": name, "content": content, "styles": styles, "category": cat, "wikiart_styles": allowed,
               "pool_size": int(len(pool)), "tau": a.tau, "alpha": a.alpha, "sem": a.sem, "rerank": a.rerank,
               "n_sem": a.n_sem, "gallery_gram_spread": gram.spread if gram else None, "order": a.order,
               "style_pool": sty_info, "low_clusters": []}
        for k, v in low:
            m = lab == int(k)
            crop = masked_crop(img, m)
            crop_path = os.path.join(odir, f"crop_c{k}.png")
            crop.save(crop_path)
            q = clip.images([crop])[0]
            label = None
            if a.sem == "text":
                label = VOCAB[int(np.argmax(vocab_emb @ q))]
                q = clip.texts([f"a painting of a {label}"])[0]
            s_sem = zscore(emb[pool] @ q)
            if not len(pool):  # no painting is close enough in style -> leave this cluster to the fallback
                score, top, gd_of = s_sem, [], {}
            elif a.order == "style_first":
                score = s_sem
                top = np.argsort(-s_sem)[:a.k]
                gd_of = {}
            elif a.rerank == "gram":
                # two-stage: top-n_sem by semantics only, then the k closest to the gallery's mean Gram (style only)
                score = s_sem
                sem_top = np.argsort(-s_sem)[:a.n_sem]
                gd = np.array([gram.dist_to_gallery(os.path.join(a.wikiart, meta[pool[i]]["path"])) for i in sem_top])
                gd_of = dict(zip(sem_top.tolist(), gd.tolist()))
                top = sem_top[np.argsort(gd)[:a.k]]
            else:
                score = a.alpha * s_sem + (1 - a.alpha) * s_sty
                top = np.argsort(-score)[:a.k]
                gd_of = {}
            cands = [{"path": meta[pool[i]]["path"], "style": meta[pool[i]]["style"], "genre": meta[pool[i]]["genre"],
                      "artist": meta[pool[i]]["artist"], "z_sem": float(s_sem[i]), "cos_sem": float(emb[pool[i]] @ q), "z_sty": float(s_sty[i]),
                      "score": float(score[i]), "gram_dist": float(gd_of[i]) if i in gd_of else None} for i in top]
            res["low_clusters"].append({"cluster": int(k), "area": v.get("area"), "old_sim": v["similarity"],
                                        "old_match": v["style_image"], "label": label, "crop": crop_path,
                                        "candidates": cands, "chosen": None})

        if a.recolor:  # colour-normalize every candidate to the original gallery before verifying / adding it
            gal_lab = np.concatenate([lab_pixels(s) for s in styles])
            rdir = os.path.join(odir, "recolored")
            os.makedirs(rdir, exist_ok=True)
            for c in res["low_clusters"]:
                for cand in c["candidates"]:
                    out = os.path.join(rdir, os.path.basename(cand["path"]))
                    cand["used_path"] = os.path.abspath(recolor(os.path.join(a.wikiart, cand["path"]), gal_lab, out))
            res["recolor"] = "reinhard_lab"

        if verifier:
            for c in res["low_clusters"]:
                best = None
                for cand in c["candidates"]:
                    path = used_path(cand, a.wikiart)
                    new = verifier.match(content, styles + [path])
                    idx, sim = new[str(c["cluster"])]
                    acc = idx == len(styles) and sim >= a.tau
                    cand["verify"] = {"sim": sim, "matched_candidate": idx == len(styles), "accepted": acc}
                    print(f"  {name} c{c['cluster']} {cand['path']}: sim {sim:.3f} {'ACCEPT' if acc else ''}", flush=True)
                    if acc and (best is None or sim > best[1]):
                        best = (cand.get("used_path", cand["path"]), sim)
                c["chosen"] = best[0] if best else None

        json.dump(res, open(os.path.join(odir, "retrieval.json"), "w"), indent=2)
        sheet(res, a.wikiart, os.path.join(odir, "retrieval.png"))
        add_nov = list(dict.fromkeys(used_path(c["candidates"][0], a.wikiart)
                                     for c in res["low_clusters"] if c["candidates"]))
        jobs_nov.append(" ".join([name, content] + styles + add_nov))
        if verifier:
            add = list(dict.fromkeys(os.path.join(a.wikiart, c["chosen"]) for c in res["low_clusters"] if c["chosen"]))
            jobs_full.append(" ".join([name, content] + styles + add))
        print(f"{name}: {len(low)} low cluster(s), pool {len(pool)} ({cat} -> {allowed if len(pool) < len(meta) else 'no filter'})", flush=True)

    suffix = "" if a.sem == "image" else f"_{a.sem}"
    update_jobs(os.path.join(a.out, f"jobs_rag_noverify{suffix}.txt"), jobs_nov)
    if verifier:
        update_jobs(os.path.join(a.out, f"jobs_rag_full{suffix}.txt"), jobs_full)
    print("done ->", a.out)


def update_jobs(path, lines):
    """Replace/add job lines by run name, keeping runs from earlier calls (e.g. a --names subset)."""
    jobs = {}
    if os.path.isfile(path):
        jobs = {l.split()[0]: l for l in open(path).read().splitlines() if l.strip()}
    jobs.update({l.split()[0]: l for l in lines})
    open(path, "w").write("\n".join(jobs[k] for k in sorted(jobs)) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", default="experiments/jobs_rag_candidates.txt")
    p.add_argument("--names", default="", help="regex on run names")
    p.add_argument("--scan", default="outputs/rag_scan", help="where the --match_only runs are")
    p.add_argument("--out", default="outputs/rag/retrieval")
    p.add_argument("--wikiart", default=os.environ.get("WIKIART_DIR", "data/wikiart"))
    p.add_argument("--index", default="clip_L14.npy")
    p.add_argument("--sem", choices=["image", "text"], default="image")
    p.add_argument("--alpha", type=float, default=0.8, help="weight of the semantic score (0.5 was pulled to the gallery content, see trials)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--rerank", choices=["none", "gram"], default="none",
                   help="gram = two-stage: top --n_sem by semantics only, then the k with the smallest VGG Gram "
                        "distance to the gallery (alpha is ignored)")
    p.add_argument("--n_sem", type=int, default=30)
    p.add_argument("--order", choices=["mixed", "style_first"], default="mixed",
                   help="style_first: pool = WikiArt paintings within the gallery's own VGG style spread "
                        "(build_style_index.py), then rank that pool by semantics only (ignores --alpha / STYLE_MAP)")
    p.add_argument("--sty_factor", type=float, default=1.0, help="style_first: threshold = factor * gallery spread")
    p.add_argument("--n_sty", type=int, default=500, help="style_first: at most this many in-style paintings")
    p.add_argument("--recolor", action="store_true",
                   help="Reinhard Lab colour transfer of each candidate to the original gallery before verify/add")
    p.add_argument("--tau", type=float, default=0.35)
    p.add_argument("--min_area", type=float, default=0.10)
    p.add_argument("--max_clusters", type=int, default=0,
                   help="largest low clusters to query, 0 = all (2 in the benchmark runs under outputs/rag/bench*)")
    p.add_argument("--no_style_filter", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--clip_device", default=None)
    p.add_argument("--model_name", default="pretrained_models/runwayml_stable-diffusion-v1-5")
    p.add_argument("--noise_steps", type=int, default=15)
    main(p.parse_args())
