"""Run StyleGallery like demo.py, and also save how content clusters were matched to style clusters.

Outputs in --output_folder:
  result.png      stylized image
  matches.json    per content cluster: matched style image / cluster / similarity
  match_vis.png   row 1: content image + its clusters
                  row 2+: each style image + its clusters; style clusters that received a match
                  are drawn in the color of the content cluster matched to them (gray = unused)
  args.json       the arguments used
"""
import os
import sys
import json
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from diffusers import DDIMScheduler
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import utils  # noqa: E402
from fallback_pipeline import FallbackStyleGallery  # noqa: E402

PALETTE = plt.get_cmap("tab10").colors


def mask_to_np(mask):
    m = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    return m.squeeze().astype(np.int64)


def upsample(m, size=512):
    return np.array(Image.fromarray(m.astype(np.int32)).resize((size, size), Image.NEAREST))


def overlay(img, label_map, color_of, alpha=0.55):
    out = img.astype(np.float32) / 255.0
    color = np.zeros_like(out)
    for lab in np.unique(label_map):
        color[label_map == lab] = color_of(int(lab))
    return (1 - alpha) * out + alpha * color


def save_match_vis(content_path, content_mask, style_paths, style_masks, matches, path):
    c_img = np.array(Image.open(content_path).convert("RGB").resize((512, 512)))
    c_lab = upsample(mask_to_np(content_mask))
    c_ids = sorted(int(x) for x in np.unique(c_lab))
    c_color = {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(c_ids)}

    # style (idx, cluster) -> list of content clusters matched to it
    used = {}
    for cc, m in matches.items():
        used.setdefault((m["style_dict_index"], m["style_cluster"]), []).append(int(cc))

    rows = 1 + len(style_paths)
    fig, axes = plt.subplots(rows, 2, figsize=(8, 4 * rows))
    axes = np.atleast_2d(axes)

    axes[0, 0].imshow(c_img); axes[0, 0].set_title("content")
    axes[0, 1].imshow(overlay(c_img, c_lab, lambda l: c_color[l]))
    legend = [f"c{cc} -> s{m['style_dict_index']}:{m['style_cluster']} ({m['similarity']:.2f})"
              for cc, m in sorted(matches.items(), key=lambda kv: int(kv[0]))]
    axes[0, 1].set_title("content clusters")
    for cc in c_ids:
        axes[0, 1].plot([], [], "s", color=c_color[cc], label=f"c{cc}")
    axes[0, 1].legend(loc="upper right", fontsize=7)
    axes[0, 1].text(0, 540, "\n".join(legend), va="top", fontsize=7, family="monospace")

    for i, (sp, sm) in enumerate(zip(style_paths, style_masks)):
        s_img = np.array(Image.open(sp).convert("RGB").resize((512, 512)))
        s_lab = upsample(mask_to_np(sm))

        def s_color(lab, i=i):
            ccs = used.get((i, lab))
            return c_color[ccs[0]] if ccs else (0.5, 0.5, 0.5)

        axes[i + 1, 0].imshow(s_img); axes[i + 1, 0].set_title(f"style{i}: {os.path.basename(sp)}")
        axes[i + 1, 1].imshow(overlay(s_img, s_lab, s_color))
        tags = [f"s{i}:{lab}<-" + ",".join(f"c{c}" for c in used[(i, lab)])
                for lab in sorted(int(x) for x in np.unique(s_lab)) if (i, lab) in used]
        axes[i + 1, 1].set_title("matched (gray = unused)\n" + "  ".join(tags), fontsize=8)

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def rag_targets(rag_dir, name, styles):
    """{content cluster: index in styles of the painting chosen for it}, from retrieve.py / gram_gate.py / s12_prepare.py."""
    import glob
    fs = [f for x in ("gated.json", "retrieval.json") for f in glob.glob(f"{rag_dir}/**/{name}/{x}", recursive=True)]
    if not fs:  # retrieve.py writes no record when no region is below tau: nothing was added
        print(f"--rag_dir: no retrieval record for {name} in {rag_dir} -> no painting added")
        return {}
    base, out = [os.path.basename(s) for s in styles], {}
    for c in json.load(open(fs[0]))["low_clusters"]:
        p = c["gated"] if "gated" in c else c.get("chosen")
        if p and os.path.basename(p) in base:
            out[c["cluster"]] = base.index(os.path.basename(p))
    return out


def main(args):
    if args.rag_dir:
        args.added_for = json.dumps(rag_targets(args.rag_dir, os.path.basename(os.path.normpath(args.output_folder)), args.style_images))
    os.makedirs(args.output_folder, exist_ok=True)
    with open(os.path.join(args.output_folder, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scheduler = DDIMScheduler.from_pretrained(args.model_name, subfolder="scheduler")
    controller = utils.Controller(self_layers=(args.start_layer, args.end_layer))
    pipe = FallbackStyleGallery.from_pretrained(args.model_name, scheduler=scheduler, safety_checker=None).to(device)
    pipe.configure_fallback(tau=args.fb_tau, mode=args.fb_mode, weight=args.fb_weight)
    pipe.configure_added(json.loads(args.added_for) if args.added_for else None)
    pipe.extractor = pipe.unet
    torch.manual_seed(args.seed)

    # no_grad: pipeline.match_content_style_clusters runs a Transformer per cluster without no_grad,
    # so the autograd graph grows with #style images and OOMs (~20 styles on 24GB). The features are
    # only used for similarity scores, so this does not change the matching.
    content_mask = None
    if args.content_mask_path:
        cache = utils.get_route(args.content_image)
        if os.path.isfile(cache):
            if not args.refresh_cache:
                raise SystemExit(f"{cache} exists: the pipeline would reuse its old clusters and IGNORE the mask. "
                                 "Rerun with --refresh_cache (deletes that cache file) or use a new content filename.")
            os.remove(cache)
            print("removed stale cache", cache)
        content_mask = utils.convert_mask_to_array(args.content_mask_path)
    if args.c_ratio_obj is not None:
        if content_mask is None:
            raise SystemExit("--c_ratio_obj needs --content_mask_path (non-black pixels = object)")
        pipe.configure_region_content(mask64=content_mask > 0, c_obj=args.c_ratio_obj)
        print(f"content weight: object {args.c_ratio_obj}, elsewhere {args.c_ratio}")
    with torch.no_grad():
        cluster_matches, content_dict, style_dict = pipe.cluster_match(
            args.content_image, args.style_images, steps=args.noise_steps, use_sam=False, use_depth=True,
            content_original_mask=content_mask,
        )
    c_lab = mask_to_np(content_dict["mask"])
    matches = {
        str(int(k)): {
            "area": float((c_lab == int(k)).mean()),  # fraction of the content image in this cluster
            "style_dict_index": int(v["style_dict_index"]),
            "style_image": os.path.basename(args.style_images[int(v["style_dict_index"])]),
            "style_cluster": int(v["style_cluster"]),
            "similarity": float(v["similarity"]),
            "fallback": bool(pipe.is_fallback(v)),
        }
        for k, v in cluster_matches.items()
    }
    with open(os.path.join(args.output_folder, "matches.json"), "w") as f:
        json.dump(matches, f, indent=2)
    np.save(os.path.join(args.output_folder, "clusters.npy"), c_lab)  # content cluster label map (for RAG crops)
    print("matches:", json.dumps(matches))

    save_match_vis(args.content_image, content_dict["mask"], args.style_images,
                   [d["mask"] for d in style_dict], matches,
                   os.path.join(args.output_folder, "match_vis.png"))

    if args.match_only:
        print("match_only: skip style transfer")
        return

    out = pipe.style_transfer(
        content_dict=content_dict, style_dict=style_dict, controller=controller,
        cluster_matches=cluster_matches, num_optimize_steps=args.num_optimize_steps,
        iters=1, c_ratio=args.c_ratio,
    )
    save_image(out, os.path.join(args.output_folder, "result.png"))
    print("saved", args.output_folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="pretrained_models/runwayml_stable-diffusion-v1-5")
    p.add_argument("--content_image", required=True)
    p.add_argument("--style_images", nargs="+", required=True)
    p.add_argument("--output_folder", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start_layer", type=int, default=10)
    p.add_argument("--end_layer", type=int, default=16)
    p.add_argument("--noise_steps", type=int, default=15)
    p.add_argument("--num_optimize_steps", type=int, default=150)
    p.add_argument("--c_ratio", type=float, default=0.26)
    p.add_argument("--fb_tau", type=float, default=None, help="match similarity threshold for fallback (None = original method)")
    p.add_argument("--fb_mode", choices=["global", "weak"], default="global")
    p.add_argument("--fb_weight", type=float, default=0.3, help="style-loss weight for low-confidence clusters in weak mode")
    p.add_argument("--content_mask_path", default=None,
                   help="512x512 colour mask: each non-black colour becomes its own cluster, black = auto clustering")
    p.add_argument("--c_ratio_obj", type=float, default=None,
                   help="content-loss weight inside the object mask (default: same as --c_ratio everywhere)")
    p.add_argument("--refresh_cache", action="store_true", help="delete the content's precompute cache so the mask is used")
    p.add_argument("--added_for", default=None,
                   help='JSON {content cluster: index in --style_images} of retrieved paintings; each is only usable by its cluster')
    p.add_argument("--rag_dir", default=None,
                   help="retrieval output folder: fill --added_for from the record of this run (= basename of --output_folder)")
    p.add_argument("--match_only", action="store_true", help="only cluster+match (fills the precompute cache)")
    main(p.parse_args())
