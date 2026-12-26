"""Style metrics that do not compare with the gallery AVERAGE (style_gram does, which favours the global fallback).

Block metrics follow the text of the StyleGallery paper (arXiv 2603.10354, "Style" and "Gram" of Table 1): 512x512
images are split into 16 non-overlapping 128x128 blocks, each block of the result is matched to its nearest block of
any gallery painting, and the matched similarities / distances are averaged. The paper gives no code, VGG layers or
feature normalisation, so the numbers are comparable between our runs only, not with Table 1:
  style_score  (higher) cosine of the blocks' VGG16 channel mean+std (relu1_2..relu4_3), averaged over the layers
  block_gram   (lower)  mean L1 distance of the blocks' VGG16 Gram matrices, summed over the layers
The paper mentions both the Hungarian algorithm and the nearest block; nearest is used here because galleries have
1 to 9 paintings.
  csd_mean / csd_max (higher)  cosine of the CSD style descriptor (arXiv 2404.01292, ViT-L, weights
               tomg-group-umd/CSD-ViT-L) of the result and the gallery paintings: mean over paintings / best painting

Usage: CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/style_metrics.py   (sanity check on the repo's style/ images)
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_rag import DEV, Gram, load, lpips  # noqa: E402


class BlockStyle:
    def __init__(self, lp=None):
        self.net = (lp or lpips.LPIPS(net="vgg", verbose=False).to(DEV).eval()).net
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def blocks(self, x):
        """x: 1x3x512x512 in [0,1] -> per layer (16 x 2C stats, 16 x C*C Gram)"""
        b = F.unfold(x, 128, stride=128)[0].t().reshape(16, 3, 128, 128)
        out = []
        for f in list(self.net((b - self.mean) / self.std))[:4]:
            n, c, h, w = f.shape
            f = f.reshape(n, c, h * w)
            stats = torch.cat([f.mean(2), f.std(2)], 1)
            out.append((F.normalize(stats, dim=1), (torch.bmm(f, f.transpose(1, 2)) / (c * h * w)).reshape(n, -1)))
        return out

    def score(self, res, gallery):
        """res: blocks(result); gallery: list of blocks(painting) -> style_score, block_gram"""
        sim = sum(r[0] @ torch.cat([g[l][0] for g in gallery]).t() for l, r in enumerate(res)) / len(res)
        d = sum(torch.cdist(r[1], torch.cat([g[l][1] for g in gallery]), p=1) for l, r in enumerate(res))
        return float(sim.max(1).values.mean()), float(d.min(1).values.mean())


class CSD:
    def __init__(self):
        from huggingface_hub import hf_hub_download
        from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModelWithProjection
        clip = "openai/clip-vit-large-patch14"
        # the checkpoint also holds the training arguments: allow only these inert types, no arbitrary pickles
        ok = [argparse.Namespace, np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64"))]
        with torch.serialization.safe_globals(ok):
            s = torch.load(hf_hub_download("tomg-group-umd/CSD-ViT-L", "pytorch_model.bin"), map_location="cpu", weights_only=True)
        s = {k.replace("module.", "", 1): v for k, v in s.get("model_state_dict", s).items()}
        o, b = {}, "backbone."
        o["vision_model.embeddings.class_embedding"] = s[b + "class_embedding"]
        o["vision_model.embeddings.position_embedding.weight"] = s[b + "positional_embedding"]
        o["vision_model.embeddings.patch_embedding.weight"] = s[b + "conv1.weight"]
        o["visual_projection.weight"] = s["last_layer_style"].t()
        for t in ("weight", "bias"):
            o[f"vision_model.pre_layrnorm.{t}"] = s[b + f"ln_pre.{t}"]
            o[f"vision_model.post_layernorm.{t}"] = s[b + f"ln_post.{t}"]
            for i in range(24):
                q, p = f"{b}transformer.resblocks.{i}.", f"vision_model.encoder.layers.{i}."
                for n, v in zip("qkv", s[f"{q}attn.in_proj_{t}"].chunk(3)):
                    o[f"{p}self_attn.{n}_proj.{t}"] = v
                for x, y in (("attn.out_proj", "self_attn.out_proj"), ("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"),
                             ("mlp.c_fc", "mlp.fc1"), ("mlp.c_proj", "mlp.fc2")):
                    o[f"{p}{y}.{t}"] = s[f"{q}{x}.{t}"]
        self.model = CLIPVisionModelWithProjection(CLIPVisionConfig.from_pretrained(clip))
        self.model.load_state_dict({k: v.float().contiguous() for k, v in o.items()}, strict=True)
        self.model.to(DEV).eval()
        self.proc = CLIPImageProcessor.from_pretrained(clip)

    @torch.no_grad()
    def emb(self, path):
        x = self.proc(images=Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC), return_tensors="pt")
        return F.normalize(self.model(x["pixel_values"].to(DEV)).image_embeds, dim=-1)[0]


if __name__ == "__main__":
    # every painting against every other painting of style/: is the same folder closer than another folder?
    bs, csd = BlockStyle(), CSD()
    fs = [f for d in sorted(glob.glob("style/*/")) for f in sorted(glob.glob(d + "*.*"))[:6] if f.lower().endswith((".png", ".jpg"))]
    fs = [f for f in fs if "processed_data" not in f]
    cat = np.array([f.split("/")[1] for f in fs])
    B, E = [bs.blocks(load(f)) for f in fs], torch.stack([csd.emb(f) for f in fs])
    M = np.array([[bs.score(a, [b]) for b in B] for a in B])
    M = {"style_score": M[..., 0], "block_gram": -M[..., 1], "csd": (E @ E.t()).cpu().numpy()}
    g = Gram(lpips.LPIPS(net="vgg", verbose=False).to(DEV).eval())
    G = [g.grams(load(f)) for f in fs]
    M["style_gram"] = np.array([[-Gram.dist(a, b) for b in G] for a in G])  # the whole-image metric used so far
    off, same = ~np.eye(len(fs), dtype=bool), cat[:, None] == cat[None]
    print(len(fs), "paintings,", len(set(cat)), "folders; chance top-1 =", round(float(same[off].mean()), 3))
    for k, m in M.items():
        a, b = m[same & off], m[~same]
        auc = (a[:, None] > b[None]).mean()
        top1 = np.mean([cat[np.where(off[i], m[i], -np.inf).argmax()] == cat[i] for i in range(len(fs))])
        print(f"{k:12s} same folder {a.mean():.3f}  other {b.mean():.3f}  AUC {auc:.3f}  top-1 same folder {top1:.3f}")
