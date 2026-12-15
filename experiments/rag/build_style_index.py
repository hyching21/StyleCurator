"""Style index for the WikiArt images: VGG16 channel mean/std (AdaIN statistics) at relu1_2..relu4_3.

This is a compact (1920-d) stand-in for the Gram matrix: it describes colour, brush stroke and texture
statistics and (unlike CLIP) carries little information about *what* is painted. The VGG16 is the same
network the style_gram metric uses (lpips' vgg16, ImageNet normalization).

Writes <wikiart>/vgg_stats.npy (N x 1920, float16, row i = meta.csv row i; raw, not normalized).
Resumable via <wikiart>/_vgg_chunks/.

Usage:
  CUDA_VISIBLE_DEVICES=<gpu> python experiments/rag/build_style_index.py [--wikiart DIR] [--size 256]
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class VGGStats:
    """Per-layer channel mean and std of VGG16 relu1_2, relu2_2, relu3_3, relu4_3 -> 2*(64+128+256+512) dims."""

    def __init__(self, size=256):
        import lpips
        self.net = lpips.LPIPS(net="vgg", verbose=False).net.to(DEV).eval()
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    def load(self, path):
        im = Image.open(path).convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(255)

    @torch.no_grad()
    def __call__(self, x):  # x: B x 3 x S x S in [0, 1]
        feats = self.net((x.to(DEV) - self.mean) / self.std)
        out = []
        for f in list(feats)[:4]:
            f = f.flatten(2)
            out += [f.mean(-1), f.std(-1)]
        return torch.cat(out, 1).float().cpu().numpy()

    def paths(self, paths):
        return self(torch.stack([self.load(p) for p in paths]))


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, vs):
        self.paths, self.vs = paths, vs

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            return self.vs.load(self.paths[i])
        except Exception:
            return torch.zeros(3, self.vs.size, self.vs.size)


def main(a):
    meta = list(csv.DictReader(open(os.path.join(a.wikiart, "meta.csv"))))
    paths = [os.path.join(a.wikiart, r["path"]) for r in meta]
    vs = VGGStats(a.size)
    cdir = os.path.join(a.wikiart, "_vgg_chunks")
    os.makedirs(cdir, exist_ok=True)
    for s in range(0, len(paths), a.chunk):
        out = os.path.join(cdir, f"{s:06d}.npy")
        if os.path.isfile(out):
            continue
        dl = torch.utils.data.DataLoader(DS(paths[s:s + a.chunk], vs), batch_size=a.bs, num_workers=a.workers)
        np.save(out, np.concatenate([vs(x) for x in dl]).astype(np.float16))
        print(f"{min(s + a.chunk, len(paths))}/{len(paths)}", flush=True)
    allv = np.concatenate([np.load(os.path.join(cdir, f"{s:06d}.npy")) for s in range(0, len(paths), a.chunk)])
    np.save(os.path.join(a.wikiart, "vgg_stats.npy"), allv)
    print("wrote", allv.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wikiart", default=os.environ.get("WIKIART_DIR", "data/wikiart"))
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--chunk", type=int, default=5000)
    p.add_argument("--workers", type=int, default=8)
    main(p.parse_args())
