"""Global Fallback plus the matched region of one generated reference, in a single attention."""
import torch
import torch.nn.functional as F

import utils
from experiments.fallback_pipeline import FallbackStyleGallery


def _resize_mask(mask, tokens):
    size = int(tokens ** 0.5)
    return F.interpolate(mask[None, None].float(), size=(size, size), mode="nearest").reshape(-1)


class HybridStyleGallery(FallbackStyleGallery):
    """style_dict must be the original gallery followed by the generated reference.

    Content clusters in `generated` attend to the keys/values of the whole original gallery concatenated with
    the tokens of their matched generated region. All other clusters go through FallbackStyleGallery unchanged.
    """
    generated = None

    def configure_generated(self, generated=None):
        """generated: {content cluster: cluster of the generated reference}; None = plain FallbackStyleGallery."""
        self.generated = None if generated is None else {int(c): int(g) for c, g in generated.items()}

    def get_style_loss(self, cluster_matches, precomputed_c_masks, precomputed_s_masks,
                       self_q, self_out, style_attn_dict, mask_cache):
        if self.generated is None:
            return super().get_style_loss(cluster_matches, precomputed_c_masks, precomputed_s_masks,
                                          self_q, self_out, style_attn_dict, mask_cache)
        gallery, reference = style_attn_dict[:-1], style_attn_dict[-1]
        others = {c: m for c, m in cluster_matches.items() if int(c) not in self.generated}
        loss = super().get_style_loss(others, precomputed_c_masks, precomputed_s_masks,
                                      self_q, self_out, gallery, mask_cache)

        layers = range(len(self_q))
        gallery_k = [torch.cat([a["k"][l] for a in gallery], dim=2).float() for l in layers]
        gallery_v = [torch.cat([a["v"][l] for a in gallery], dim=2).float() for l in layers]
        for c_id, c_mask in precomputed_c_masks.items():
            if int(c_id) not in self.generated:
                continue
            region = reference["mask"].float() == self.generated[int(c_id)]
            q, out, k, v = [], [], [], []
            for l in layers:
                m = _resize_mask(c_mask, self_q[l].shape[2])[None, None, :, None]
                q.append(self_q[l] * m)
                out.append(self_out[l] * m)
                tokens = _resize_mask(region, reference["k"][l].shape[2]).nonzero()[:, 0]
                k.append(torch.cat([gallery_k[l], reference["k"][l][:, :, tokens].float()], dim=2))
                v.append(torch.cat([gallery_v[l], reference["v"][l][:, :, tokens].float()], dim=2))
            loss = loss + utils.style_loss(q, k, v, out, scale=1.5)
        return loss
