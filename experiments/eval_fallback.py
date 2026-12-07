"""Quantitative comparison of base vs fallback runs (outputs/fallback/<case>__<variant>/).

Global metrics (whole image):
  content_lpips  LPIPS(result, content)              lower  = content better preserved
  content_ssim   SSIM(result, content), grayscale    higher = content better preserved
  style_gram     Gram distance(result, gallery)      lower  = closer to the gallery's overall style
Region metrics, averaged over the low-confidence clusters (match similarity < tau):
  reg_lpips      LPIPS spatial map averaged inside the region         lower  = region content preserved
  reg_gram       masked Gram distance(region of result, gallery)      lower  = region still carries gallery style
  reg_src_dist   Lab mean/std distance(region of result, wrongly matched style region)
                 higher = less copied from the low-confidence source

Usage: python experiments/eval_fallback.py [--root outputs/fallback] [--tau 0.35]
Writes <root>/metrics.csv and prints a per-variant summary.
"""
import os
import sys
import json
import glob
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import lpips  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import utils  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = 512


def load(path):
    im = Image.open(path).convert("RGB").resize((S, S), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEV)


def up(mask64):
    m = torch.as_tensor(mask64).float().reshape(1, 1, 64, 64).to(DEV)
    return F.interpolate(m, size=(S, S), mode="nearest")


# ---------------- SSIM (gaussian window, grayscale) ----------------
def ssim(a, b):
    g = lambda x: (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    a, b = g(a), g(b)
    k = torch.exp(-(torch.arange(11, device=DEV) - 5.0) ** 2 / (2 * 1.5 ** 2)); k = k / k.sum()
    w = (k[:, None] * k[None, :]).reshape(1, 1, 11, 11)
    f = lambda x: F.conv2d(x, w, padding=5)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean().item()


# ---------------- VGG16 Gram (reuses LPIPS' VGG backbone) ----------------
class Gram:
    def __init__(self, lp):
        self.net = lp.net  # lpips.pretrained_networks.vgg16, returns relu1_2..relu5_3
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)

    @torch.no_grad()
    def grams(self, x, mask=None):
        feats = self.net((x - self.mean) / self.std)
        out = []
        for f in list(feats)[:4]:  # relu1_2, relu2_2, relu3_3, relu4_3
            b, c, h, w = f.shape
            if mask is not None:
                m = F.interpolate(mask, size=(h, w), mode="nearest")
                f = f * m
                n = m.sum().clamp(min=1.0)
            else:
                n = h * w
            f = f.reshape(c, h * w)
            out.append((f @ f.t()) / (c * n))
        return out

    @staticmethod
    def dist(g1, g2):
        return float(sum(((a - b) ** 2).sum() for a, b in zip(g1, g2)))


def lab_stats(img, mask):
    """mean/std of Lab inside mask (approx. sRGB->Lab)."""
    x = img[0].permute(1, 2, 0).reshape(-1, 3)
    m = mask.reshape(-1) > 0.5
    x = x[m]
    if x.shape[0] < 16:
        return None
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    M = torch.tensor([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]], device=DEV)
    xyz = lin @ M.t() / torch.tensor([0.9505, 1.0, 1.089], device=DEV)
    fx = torch.where(xyz > 0.008856, xyz ** (1 / 3), 7.787 * xyz + 16 / 116)
    L = 116 * fx[:, 1] - 16; A = 500 * (fx[:, 0] - fx[:, 1]); B = 200 * (fx[:, 1] - fx[:, 2])
    lab = torch.stack([L, A, B], 1)
    return torch.cat([lab.mean(0), lab.std(0)])


def main(a):
    lp = lpips.LPIPS(net="vgg", spatial=True, verbose=False).to(DEV).eval()
    gram = Gram(lp)
    rows = []
    for run in sorted(glob.glob(os.path.join(a.root, "*__*"))):
        if not os.path.isfile(os.path.join(run, "result.png")):
            continue
        case, variant = os.path.basename(run).rsplit("__", 1)
        args = json.load(open(os.path.join(run, "args.json")))
        matches = json.load(open(os.path.join(run, "matches.json")))
        res, con = load(os.path.join(run, "result.png")), load(args["content_image"])
        styles = [load(p) for p in args["style_images"]]

        with torch.no_grad():
            lp_map = lp(res * 2 - 1, con * 2 - 1)  # [1,1,S,S]
        g_res = gram.grams(res)
        g_gal = [torch.stack(x).mean(0) for x in zip(*[gram.grams(s) for s in styles])]  # gallery mean Gram

        c_data = torch.load(utils.get_route(args["content_image"]), weights_only=False)
        c_mask = c_data["mask"].cpu().numpy().reshape(64, 64)
        low = [(int(k), v) for k, v in matches.items() if v["similarity"] < a.tau]
        reg_lp, reg_gram, reg_src = [], [], []
        for cid, m in low:
            cm = up(c_mask == cid)
            if cm.sum() < 256:
                continue
            reg_lp.append(float((lp_map * cm).sum() / cm.sum()))
            g_reg = gram.grams(res, cm)
            reg_gram.append(Gram.dist(g_reg, g_gal))
            s_data = torch.load(utils.get_route(args["style_images"][m["style_dict_index"]]), weights_only=False)
            sm = up(s_data["mask"].cpu().numpy().reshape(64, 64) == m["style_cluster"])
            r_stats, s_stats = lab_stats(res, cm), lab_stats(styles[m["style_dict_index"]], sm)
            if r_stats is not None and s_stats is not None:
                reg_src.append(float((r_stats - s_stats).norm()))
        mean = lambda v: float(np.mean(v)) if v else float("nan")
        rows.append(dict(
            case=case, variant=variant, n_low=len(low), n_clusters=len(matches),
            content_lpips=float(lp_map.mean()), content_ssim=ssim(res, con), style_gram=Gram.dist(g_res, g_gal),
            reg_lpips=mean(reg_lp), reg_gram=mean(reg_gram), reg_src_dist=mean(reg_src),
        ))
        print(f"{case:30s} {variant:9s} " + " ".join(f"{k}={v:.4f}" for k, v in rows[-1].items() if isinstance(v, float)))

    keys = ["content_lpips", "content_ssim", "style_gram", "reg_lpips", "reg_gram", "reg_src_dist"]
    with open(os.path.join(a.root, "metrics.csv"), "w") as f:
        f.write(",".join(["case", "variant", "n_low", "n_clusters"] + keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ["case", "variant", "n_low", "n_clusters"] + keys) + "\n")

    print("\n=== mean over cases (variant), and paired diff vs base ===")
    by = {}
    for r in rows:
        by.setdefault(r["variant"], {})[r["case"]] = r
    base = by.get("base", {})
    for v, d in by.items():
        line = f"{v:9s} n={len(d):2d} "
        for k in keys:
            vals = [d[c][k] for c in d if not np.isnan(d[c][k])]
            line += f"{k}={np.mean(vals):.4f} "
        print(line)
        if v != "base":
            diff = "          paired Δ vs base: "
            for k in keys:
                p = [d[c][k] - base[c][k] for c in d if c in base and not np.isnan(d[c][k]) and not np.isnan(base[c][k])]
                wins = sum((x < 0) if k in ("content_lpips", "style_gram", "reg_lpips", "reg_gram") else (x > 0) for x in p)
                diff += f"{k}={np.mean(p):+.4f}({wins}/{len(p)} better) "
            print(diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/fallback")
    p.add_argument("--tau", type=float, default=0.35)
    main(p.parse_args())
