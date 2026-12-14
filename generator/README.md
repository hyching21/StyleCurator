# Generator: style references for unmatched content regions

StyleGallery matches every content region to its most similar region in the gallery. When the gallery has no
counterpart (for example a cat with a gallery of city scenes), the match score is low and the matched style is
wrong. The team's Global Fallback replaces such a match with the style of the whole gallery. This module adds one
generated image that shows the missing object in the gallery's style, and uses it together with the Fallback.

## How it works

1. Match the content with the original gallery. Regions with a score below 0.35 are low-confidence.
   If there are none, neither the captioner nor the generator is loaded and the result is that of the original method.
2. Crop the low-confidence region and name its main subject with Qwen3-VL-2B-Instruct, e.g. `a cat`. The model
   runs locally with greedy decoding and is released before SDXL is loaded. `--prompt` replaces this step.
3. Generate one reference with SDXL + InstantStyle:
   - **style**: the complete original gallery, as one IP-Adapter image list (style block only);
   - **object**: the short phrase from step 2;
   - **layout**: simplified Canny edges of the content region, with a weak ControlNet (scale 0.2).
4. Match again with the generated image added, and take its best region for each low-confidence region.
5. Run the style transfer. A low-confidence region attends to the keys/values of **all original gallery images
   plus the matched generated region**, concatenated in one attention. If the generated image
   does not beat the region's best match in the original gallery, the region gets the plain Global Fallback.
   All other regions keep their original match.

| File | Content |
|---|---|
| `run.py` | full pipeline: matching, captioning, generation, style transfer |
| `caption.py` | object phrase for a crop (Qwen3-VL-2B-Instruct) |
| `generate.py` | SDXL + InstantStyle generation only |
| `crop.py` | region crop and Canny edges |
| `hybrid_pipeline.py` | `HybridStyleGallery`, a subclass of `FallbackStyleGallery` |

## Installation

1. Create the environment and download the StyleGallery weights as described in the [main README](../README.md),
   section 1. `requirements_min.txt` already contains everything this module needs (tested with Python 3.10,
   torch 2.6.0, diffusers 0.36.0, transformers 4.57.6). Qwen3-VL needs transformers 4.57 or later.
2. The models below are public and need no token. They are downloaded to the Hugging Face cache on first use
   (set `HF_HOME` to change the location), or in advance:

```bash
hf download Qwen/Qwen3-VL-2B-Instruct
hf download stabilityai/stable-diffusion-xl-base-1.0 --include "*.json" "*.txt" "*.fp16.safetensors"
hf download h94/IP-Adapter --include "sdxl_models/ip-adapter_sdxl.bin" "sdxl_models/image_encoder/*"
hf download diffusers/controlnet-canny-sdxl-1.0 --include "config.json" "*.fp16.safetensors"
```

| Model | Used for |
|---|---|
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | object phrase |
| [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | generation |
| [IP-Adapter SDXL](https://huggingface.co/h94/IP-Adapter) (InstantStyle block selection) | style |
| [ControlNet Canny SDXL](https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0) | layout |

## Usage

Run everything from the repository root. A complete example that uses only images in this repository:

```bash
CUDA_VISIBLE_DEVICES=0 python -m generator.run \
  --content_image content/0001.png \
  --style_images style/Cyberpunk/Cyberpunk00[1-5].png \
  --seed 42 \
  --output_folder outputs/generator/cat_cyberpunk
```

Outputs: `result.png`, `matches.json` (match, score, and whether the Fallback and the generated reference were
used, per region), `args.json`, and the folder `reference/` with `generated.png`, `crop.png`, `edges.png` and `prompt.txt`.

- `--prompt "a cat"` sets the object by hand and skips the captioner.
- `--generated_image path.png` uses an existing reference and skips the captioner and SDXL.
- `--edges canny` uses plain Canny edges (variant N2) instead of the simplified ones (N4).
- `--bbox X0 Y0 X1 Y1` sets the content region for the edges by hand.

Generate a reference without the style transfer:

```bash
python -m generator.generate --content_image content/0001.png --style_images style/Cyberpunk/Cyberpunk00[1-5].png \
  --bbox 0 0 512 512 --output outputs/generator/cat.png
```

### Use in your own code

`HybridStyleGallery` behaves exactly like `FallbackStyleGallery` until `configure_generated` is called:

```python
from generator.hybrid_pipeline import HybridStyleGallery

pipe = HybridStyleGallery.from_pretrained(...)       # same setup as FallbackStyleGallery
pipe.configure_fallback(tau=0.35)
pipe.configure_generated({2: 3})                     # content cluster 2 uses cluster 3 of the generated image
pipe.style_transfer(style_dict=style_dict, ...)      # style_dict = original gallery + [generated image]
```

See `main()` in `run.py` for the full sequence.

## Defaults

| Parameter | Value |
|---|---|
| Low-confidence threshold `--fb_tau` | 0.35 |
| Edges `--edges` | `simple` (N4): Canny at 192 px after Gaussian blur (sigma 1.5), redrawn at 768 px |
| Canny thresholds | 50 / 200 |
| Captioner | `Qwen/Qwen3-VL-2B-Instruct`, greedy, at most 10 words, color words removed |
| ControlNet scale `--controlnet_scale` / end | 0.2 / 0.8 |
| IP-Adapter scale | 1.0, `up_blocks.0.attentions.1` only |
| Generation | 768 x 768, 30 steps, CFG 5.0, InstantStyle negative prompt |
| Crop | box around the low-confidence regions covering at least 10% of the image (all of them if none does), +15% per side, square |
| Style transfer | 150 steps, `c_ratio` 0.26, `noise_steps` 15 |
| Seed `--seed` | 42, for matching, generation and style transfer |

## Limitations

- One crop, one phrase and one reference per content image, even when several separate objects have no match.
- The phrase can still mention a wrong or secondary object, clothing or an action. Check `reference/prompt.txt` and
  use `--prompt` if needed.
- The style stays close to the Global Fallback. The gain is mainly in content preservation, and it is not
  guaranteed for every image.
- There is no minimum score for the generated region: it is used whenever it scores higher than every gallery region,
  even if both scores are low. An unrelated generated image is therefore not always rejected, and whether low-scoring
  generated regions help has not been tested. `matches.json` shows the scores.
- Generation and matching depend on the seed. GPU runs are not bit-exact.
- Needs a GPU with 24 GB of memory (tested on an RTX 3090). SD 1.5, Qwen3-VL and SDXL use the GPU in turn.
- Preprocessing is cached in `processed_data/` by file name. If you replace a content or gallery image and keep
  its name, delete its cache file.
- Content masks (`--content_mask_path`, used for harmonization) are not supported here.
