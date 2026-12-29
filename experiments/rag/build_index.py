"""CLIP ViT-L/14 image embeddings for the WikiArt images (run download_wikiart.py first).

Writes <wikiart>/clip_L14.npy (N x 768, float16, L2-normalized, row i = meta.csv row i).
Resumable: embeddings are written in chunks to <wikiart>/_emb_chunks/ and concatenated at the end.

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/build_index.py [--wikiart data/wikiart]
  (about 2-3 GB of GPU memory; CPU works too but takes hours for 81k images)
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP_ID = "openai/clip-vit-large-patch14"


class Clip:
    """Thin wrapper: normalized image / text embeddings."""

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = CLIPModel.from_pretrained(CLIP_ID, dtype=dtype).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.dtype = dtype

    @torch.no_grad()
    def images(self, ims):
        x = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
        e = self.model.get_image_features(pixel_values=x).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

    @torch.no_grad()
    def texts(self, txts):
        t = self.proc(text=txts, return_tensors="pt", padding=True).to(self.device)
        e = self.model.get_text_features(**t).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def main(a):
    rows = list(csv.DictReader(open(os.path.join(a.wikiart, "meta.csv"))))
    if a.limit:
        rows = rows[:a.limit]
    chunk_dir = os.path.join(a.wikiart, "_emb_chunks" + (f"_first{a.limit}" if a.limit else ""))
    os.makedirs(chunk_dir, exist_ok=True)
    clip = Clip()
    print(f"{len(rows)} images on {clip.device}", flush=True)
    n_chunks = (len(rows) + a.chunk - 1) // a.chunk
    for c in range(n_chunks):
        out = os.path.join(chunk_dir, f"{c:04d}.npy")
        if os.path.isfile(out):
            continue
        part = rows[c * a.chunk:(c + 1) * a.chunk]
        embs = []
        for i in range(0, len(part), a.batch):
            ims = [Image.open(os.path.join(a.wikiart, r["path"])).convert("RGB") for r in part[i:i + a.batch]]
            embs.append(clip.images(ims))
        np.save(out, np.concatenate(embs).astype(np.float16))
        print(f"chunk {c + 1}/{n_chunks}", flush=True)
    emb = np.concatenate([np.load(os.path.join(chunk_dir, f"{c:04d}.npy")) for c in range(n_chunks)])
    assert len(emb) == len(rows)
    name = "clip_L14.npy" if not a.limit else f"clip_L14_first{a.limit}.npy"
    np.save(os.path.join(a.wikiart, name), emb)
    print("wrote", name, emb.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wikiart", default=os.environ.get("WIKIART_DIR", "data/wikiart"))
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (testing)")
    sys.exit(main(p.parse_args()))
