"""Generate one style reference with SDXL + InstantStyle + ControlNet-Canny.

The whole gallery is passed as the IP-Adapter image list (style block only), the prompt names the object
(written by caption.py unless --prompt is given), and the edges of the content region give a weak layout hint.

  python -m generator.generate --content_image content/0001.png --style_images style/Cyberpunk/*.png \
      --bbox 0 0 512 512 --output outputs/generator/cat.png
"""
import argparse
import os

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from .caption import describe
from .crop import EDGES, crop_region

BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
CONTROLNET = "diffusers/controlnet-canny-sdxl-1.0"
IP_ADAPTER = dict(pretrained_model_name_or_path_or_dict="h94/IP-Adapter", subfolder="sdxl_models",
                  weight_name="ip-adapter_sdxl.bin")
STYLE_BLOCK_ONLY = {"up": {"block_0": [0.0, 1.0, 0.0]}}  # InstantStyle: inject style in up_blocks.0.attentions.1
NEGATIVE_PROMPT = ("text, watermark, lowres, low quality, worst quality, deformed, glitch, low contrast, "
                   "noisy, saturation, blurry")  # InstantStyle default
SIZE, STEPS, CFG = 768, 30, 5.0
CONTROLNET_SCALE, CONTROL_END = 0.2, 0.8


def load_generator():
    controlnet = ControlNetModel.from_pretrained(CONTROLNET, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        BASE_MODEL, controlnet=controlnet, torch_dtype=torch.float16, variant="fp16", add_watermarker=False)
    pipe.load_ip_adapter(**IP_ADAPTER)
    pipe.to("cuda")
    pipe.set_ip_adapter_scale(STYLE_BLOCK_ONLY)
    return pipe


def load_crop(content_image, bbox):
    """Content region at generation size. bbox is in content pixels."""
    with Image.open(content_image) as img:
        return crop_region(img, bbox, SIZE)


def generate(pipe, crop, style_images, prompt, seed=42, edges="simple", controlnet_scale=CONTROLNET_SCALE):
    """Return (generated image, edge map). crop comes from load_crop, style_images are paths."""
    edge_map = EDGES[edges](crop)
    gallery = [Image.open(p).convert("RGB") for p in style_images]
    image = pipe(prompt=prompt, negative_prompt=NEGATIVE_PROMPT, image=edge_map, ip_adapter_image=[gallery],
                 height=SIZE, width=SIZE, num_inference_steps=STEPS, guidance_scale=CFG,
                 controlnet_conditioning_scale=controlnet_scale, control_guidance_end=CONTROL_END,
                 generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    return image, edge_map


def add_generation_args(p):
    p.add_argument("--prompt", help='the object only, e.g. "a cat" (default: described automatically)')
    p.add_argument("--edges", choices=sorted(EDGES), default="simple", help="simple = simplified Canny (default), canny = plain Canny")
    p.add_argument("--controlnet_scale", type=float, default=CONTROLNET_SCALE)


def main(args):
    crop = load_crop(args.content_image, args.bbox)
    prompt = args.prompt or describe(crop)  # the VLM is released before SDXL is loaded
    print("prompt:", prompt)
    image, edge_map = generate(load_generator(), crop, args.style_images, prompt, args.seed, args.edges,
                               args.controlnet_scale)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    image.save(args.output)
    edge_map.save(os.path.splitext(args.output)[0] + "_edges.png")
    print("saved", args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--content_image", required=True)
    p.add_argument("--style_images", nargs="+", required=True, help="the complete original gallery")
    p.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"),
                   help="content region, in pixels of the content image")
    p.add_argument("--output", required=True, help="output image path")
    p.add_argument("--seed", type=int, default=42)
    add_generation_args(p)
    main(p.parse_args())
