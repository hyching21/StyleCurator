"""StyleGallery with a low-confidence fallback for cluster matching.

The original pipeline always applies the regional style loss of the best-matching style region
(argmax), even when the match score is low (no semantic counterpart in the gallery).
For content clusters whose match similarity < fb_tau this subclass instead:
  fb_mode="global": uses keys/values of ALL style images (unmasked, concatenated) -> whole-gallery style
  fb_mode="weak"  : keeps the matched region but scales that cluster's style loss by fb_weight
fb_tau=None reproduces the original behaviour exactly.
"""
import torch

import utils
from pipeline import StyleGallery


class FallbackStyleGallery(StyleGallery):
    fb_tau = None
    fb_mode = "global"
    fb_weight = 0.3

    def configure_fallback(self, tau=None, mode="global", weight=0.3):
        assert mode in ("global", "weak")
        self.fb_tau, self.fb_mode, self.fb_weight = tau, mode, weight

    # ---------- per-region content weight (harmonization) ----------
    region_mask64 = None   # 64x64 bool array, True = object
    c_obj = None

    def configure_region_content(self, mask64=None, c_obj=None):
        """Content-loss weight c_obj inside mask64 and the normal c_ratio elsewhere (None = original)."""
        self.region_mask64 = None if mask64 is None else torch.as_tensor(mask64).bool()
        self.c_obj = c_obj

    def style_transfer(self, *args, **kwargs):
        if self.region_mask64 is None or self.c_obj is None:
            return super().style_transfer(*args, **kwargs)
        c_bg = kwargs.pop("c_ratio", 0.26)
        mask = self.region_mask64.float()
        cache = {}

        def weighted_content_loss(q_list, qc_list):
            # original: sum over layers of L1(q, qc) (mean over all tokens), times c_ratio.
            # here: per-token weight c_obj (object) / c_bg (elsewhere); equal weights == original.
            loss = 0
            for q, qc in zip(q_list, qc_list):
                n = q.shape[2]
                if n not in cache:
                    s = int(n ** 0.5)
                    m = torch.nn.functional.interpolate(mask[None, None], size=(s, s), mode="nearest").to(q.device)
                    cache[n] = (m * self.c_obj + (1 - m) * c_bg).reshape(1, 1, n, 1).to(q.dtype)
                loss = loss + (cache[n] * (q - qc.detach()).abs()).mean()
            return loss

        orig = utils.content_loss
        utils.content_loss = weighted_content_loss
        try:
            return super().style_transfer(*args, c_ratio=1.0, **kwargs)
        finally:
            utils.content_loss = orig

    # ---------- retrieved paintings restricted to the region they were retrieved for ----------
    added_for = None   # {content cluster id: style index of the painting added for it}

    def configure_added(self, added_for=None):
        """Every other region (and the global fallback) only sees the original gallery (None = no restriction)."""
        self.added_for = {int(k): int(v) for k, v in added_for.items()} if added_for else None

    def match_content_style_clusters(self, content_features, content_mask, content_image_path, style_dicts):
        if not self.added_for:
            return super().match_content_style_clusters(content_features, content_mask, content_image_path, style_dicts)
        gallery = [i for i in range(len(style_dicts)) if i not in self.added_for.values()]
        cpu, cuda = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        out = {}
        for own in [None] + sorted(set(self.added_for.values())):
            idx = gallery + ([] if own is None else [own])
            # same random state each time: the matching builds a randomly initialised Transformer
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state_all(cuda)
            m = super().match_content_style_clusters(content_features, content_mask, content_image_path,
                                                     [style_dicts[i] for i in idx])
            for c, v in m.items():
                if self.added_for.get(int(c)) == own:
                    out[c] = dict(v, style_dict_index=idx[v["style_dict_index"]])
        missing = set(self.added_for) - {int(c) for c in out}
        assert not missing, f"added_for names unknown content clusters {missing}"
        return out

    def is_fallback(self, match_info):
        return self.fb_tau is not None and match_info is not None and match_info["similarity"] < self.fb_tau

    def get_style_loss(self, cluster_matches, precomputed_c_masks, precomputed_s_masks,
                       self_q, self_out, style_attn_dict, mask_cache):
        if self.fb_tau is None:
            return super().get_style_loss(cluster_matches, precomputed_c_masks, precomputed_s_masks,
                                          self_q, self_out, style_attn_dict, mask_cache)

        def apply_mask(mask, tensors):  # same as the original implementation
            results = []
            for t in tensors:
                size = int(t.shape[2] ** 0.5)
                key = (id(mask), size)
                if key not in mask_cache:
                    m = torch.nn.functional.interpolate(mask.unsqueeze(0).unsqueeze(0), size=(size, size), mode="nearest")
                    mask_cache[key] = m.reshape(1, 1, size * size, 1)
                results.append(t * mask_cache[key])
            return results

        # whole-gallery keys/values: concatenate every style image along the token axis, per layer
        added = set(self.added_for.values()) if self.added_for else set()
        gallery = [sa for i, sa in enumerate(style_attn_dict) if i not in added]
        n_layers = len(style_attn_dict[0]["k"])
        # .float(): in the original path k/v (fp16) get multiplied by a float32 mask, which upcasts them;
        # do the same so SDPA sees matching dtypes with the float32 query.
        gallery_k = [torch.cat([sa["k"][l] for sa in gallery], dim=2).float() for l in range(n_layers)]
        gallery_v = [torch.cat([sa["v"][l] for sa in gallery], dim=2).float() for l in range(n_layers)]

        style_loss = 0.0
        for c_id, c_mask in precomputed_c_masks.items():
            m = cluster_matches.get(c_id, None)
            if m is None:
                continue
            q_c = apply_mask(c_mask, self_q)
            out_c = apply_mask(c_mask, self_out)
            if self.is_fallback(m) and self.fb_mode == "global":
                style_loss += utils.style_loss(q_c, gallery_k, gallery_v, out_c, scale=1.5)
                continue
            s_mask = precomputed_s_masks[(m["style_dict_index"], m["style_cluster"])]
            sa = style_attn_dict[m["style_dict_index"]]
            loss_c = utils.style_loss(q_c, apply_mask(s_mask, sa["k"]), apply_mask(s_mask, sa["v"]), out_c, scale=1.5)
            if self.is_fallback(m) and self.fb_mode == "weak":
                loss_c = loss_c * self.fb_weight
            style_loss += loss_c
        return style_loss
