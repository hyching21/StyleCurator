"""StyleGallery with Global Fallback and a generated reference for low-confidence regions.

Run from the repository root:
  python -m generator.run --content_image content/0001.png --style_images style/Cyberpunk/Cyberpunk00[1-5].png \
      --output_folder outputs/generator/cat_cyberpunk

Outputs: result.png, matches.json, args.json and, if a reference was generated,
reference/{generated,crop,edges}.png and reference/prompt.txt
"""
import argparse
import gc
import json
import os
import shutil

import torch
from diffusers import DDIMScheduler
from PIL import Image
from torchvision.utils import save_image

import utils

from .caption import describe
from .crop import region_bbox
from .generate import add_generation_args, generate, load_crop, load_generator
from .hybrid_pipeline import HybridStyleGallery

MIN_AREA = 0.10  # smaller low-confidence clusters do not enlarge the crop


def match(pipe, content, styles, args):
    """Cluster and match. The matcher uses a randomly initialised Transformer, so the scores depend on the RNG:
    the first pass fills the preprocessing cache, the second one matches from a fixed seed."""
    for _ in range(2):
        torch.manual_seed(args.seed)
        with torch.no_grad():
            result = pipe.cluster_match(content, styles, steps=args.noise_steps, use_sam=False, use_depth=True)
    return result


def crop_box(content_image, content_mask, low):
    mask = content_mask.squeeze().cpu().numpy()
    large = [c for c in low if (mask == c).mean() >= MIN_AREA]
    with Image.open(content_image) as img:
        return region_bbox(mask, large or low, *img.size)


def make_reference(pipe, args, bbox):
    """Write <output_folder>/reference/generated.png and return its path."""
    folder = os.path.join(args.output_folder, "reference")
    path = os.path.join(folder, "generated.png")
    os.makedirs(folder, exist_ok=True)
    if os.path.isfile(utils.get_route(path)):  # preprocessing cache of an earlier image with the same name
        os.remove(utils.get_route(path))
    if args.generated_image:
        if os.path.abspath(args.generated_image) != os.path.abspath(path):
            shutil.copyfile(args.generated_image, path)
        return path
    pipe.to("cpu")  # SD1.5, the VLM and SDXL take turns on the GPU
    torch.cuda.empty_cache()
    crop = load_crop(args.content_image, bbox)
    prompt = args.prompt or describe(crop)
    print("prompt:", prompt)
    generator = load_generator()
    image, edges = generate(generator, crop, args.style_images, prompt, args.seed, args.edges, args.controlnet_scale)
    image.save(path)
    crop.save(os.path.join(folder, "crop.png"))
    edges.save(os.path.join(folder, "edges.png"))
    with open(os.path.join(folder, "prompt.txt"), "w") as f:
        f.write(prompt + "\n")
    del generator
    gc.collect()
    torch.cuda.empty_cache()
    pipe.to("cuda")
    return path


def main(args):
    os.makedirs(args.output_folder, exist_ok=True)
    with open(os.path.join(args.output_folder, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    scheduler = DDIMScheduler.from_pretrained(args.model_name, subfolder="scheduler")
    pipe = HybridStyleGallery.from_pretrained(args.model_name, scheduler=scheduler, safety_checker=None).to("cuda")
    pipe.extractor = pipe.unet
    pipe.configure_fallback(tau=args.fb_tau)

    styles = list(args.style_images)
    matches, content_dict, style_dict = match(pipe, args.content_image, styles, args)
    low = sorted(int(c) for c, m in matches.items() if pipe.is_fallback(m))
    generated = {}
    if low:
        bbox = args.bbox or crop_box(args.content_image, content_dict["mask"], low)
        print(f"low-confidence clusters {low}, content box {tuple(bbox)}")
        styles.append(make_reference(pipe, args, bbox))
        new_matches, content_dict, style_dict = match(pipe, args.content_image, styles, args)
        for c, m in new_matches.items():
            if int(c) in low and m["style_dict_index"] == len(styles) - 1:
                matches[c], generated[int(c)] = m, int(m["style_cluster"])
        pipe.configure_generated(generated)
    else:
        print("no low-confidence cluster: VLM and generator not used")

    info = {str(int(c)): {"style_dict_index": int(m["style_dict_index"]),
                          "style_image": os.path.basename(styles[int(m["style_dict_index"])]),
                          "style_cluster": int(m["style_cluster"]), "similarity": float(m["similarity"]),
                          "fallback": int(c) in low, "generated": int(c) in generated}
            for c, m in matches.items()}
    with open(os.path.join(args.output_folder, "matches.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("matches:", json.dumps(info))

    torch.manual_seed(args.seed)
    result = pipe.style_transfer(content_dict=content_dict, style_dict=style_dict,
                                 controller=utils.Controller(self_layers=(10, 16)), cluster_matches=matches,
                                 num_optimize_steps=args.num_optimize_steps, iters=1, c_ratio=args.c_ratio)
    save_image(result, os.path.join(args.output_folder, "result.png"))
    print("saved", args.output_folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--content_image", required=True)
    p.add_argument("--style_images", nargs="+", required=True, help="the original gallery")
    p.add_argument("--output_folder", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bbox", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="content region for the edges, in content pixels (default: from the low-confidence clusters)")
    p.add_argument("--generated_image", help="use this reference instead of running SDXL")
    add_generation_args(p)
    p.add_argument("--fb_tau", type=float, default=0.35, help="clusters matching below this use the generator")
    p.add_argument("--c_ratio", type=float, default=0.26)
    p.add_argument("--noise_steps", type=int, default=15)
    p.add_argument("--num_optimize_steps", type=int, default=150)
    p.add_argument("--model_name", default="pretrained_models/runwayml_stable-diffusion-v1-5")
    main(p.parse_args())
