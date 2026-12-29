"""Public API for content-only semantic clustering refinement. Models are loaded on first use."""
import os
from pathlib import Path
import threading

__all__ = ["mode_from_env", "refine_mask", "refine_content", "release_models"]
_lock = threading.RLock()
_engines = {}


def mode_from_env():
    """SEMANTIC_CLUSTERING: unset or 0 = off (None), 1 or vlm = VLM phrases, fixed = the 41-term list."""
    value = os.environ.get("SEMANTIC_CLUSTERING", "0").strip().lower()
    modes = {"": None, "0": None, "1": "vlm", "vlm": "vlm", "fixed": "fixed"}
    if value not in modes:
        raise ValueError(f"SEMANTIC_CLUSTERING must be 0, 1, vlm or fixed, got {value!r}")
    return modes[value]


def release_models():
    """Drop cached model references after matching, e.g. before memory-heavy generation."""
    with _lock:
        _engines.clear()


def _get_engine(device):
    if device not in _engines:
        import torch
        from .weights import verify
        dino, sam = verify()
        # Construction of SAM initializes tensors before loading the state dict.
        # Keep the host pipeline's random stream intact, including the matcher.
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.inference_mode(False):
            from ._engine import Engine
            _engines[device] = Engine(dino, sam, device)
    return _engines[device]


def refine_mask(image, mask, *, device=None, return_info=False, mode="vlm"):
    """Refine a 64x64 integer label map. Inputs are a path or PIL RGB image and a
    torch.Tensor or numpy.ndarray. Return a new mask on its original device.
    mode is "vlm" or "fixed", see mode_from_env.
    No reference image, annotation, example identifier or test data is used.
    """
    import numpy as np
    from PIL import Image
    import torch

    if mode not in ("vlm", "fixed"):
        raise ValueError(f"mode must be 'vlm' or 'fixed', got {mode!r}")
    is_tensor = torch.is_tensor(mask)
    if not is_tensor and not isinstance(mask, np.ndarray):
        raise TypeError("mask must be an integer Tensor or NumPy array")
    raw = mask.detach().cpu().numpy() if is_tensor else mask
    if raw.shape != (64, 64) or raw.dtype.kind not in "iu":
        raise ValueError(f"Expected a 64x64 integer label map, got {raw.shape} {raw.dtype}")
    if raw.min() < 0 or int(raw.max()) > np.iinfo(np.int32).max - 4096:
        raise ValueError("Expected nonnegative cluster IDs with room for additional groups")
    if device is None:
        device = mask.device if is_tensor else ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Set device='cpu' or 'cuda' for the segmentation models.")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    else:
        # Match the raster orientation read by the team's utils.load_image.
        with Image.open(Path(image)) as source:
            rgb = source.convert("RGB")
    original = raw.astype(np.int32, copy=True)
    # SAM's predictor keeps per-image state. Do not interleave concurrent images.
    with _lock, torch.autocast(device_type=device.type, enabled=False):
        labels, info = _get_engine(device).run(rgb, original, mode)
    if labels.shape != raw.shape or labels.min() < 0 or labels.max() > np.iinfo(raw.dtype).max:
        raise ValueError("Result not representable in input mask dtype. Use int32 or int64.")
    result = labels.astype(raw.dtype, copy=True)
    info.update(groups_before=int(np.unique(raw).size), groups_after=int(np.unique(result).size))
    if is_tensor:
        result = torch.from_numpy(result).to(device=mask.device, dtype=mask.dtype)
    return (result, info) if return_info else result


def refine_content(content_dict, image_path=None, *, device=None, verbose=True, mode="vlm"):
    """Return a shallow copy with just 'mask' replaced. Call before cluster matching."""
    image = content_dict["image"] if image_path is None else image_path
    mask, report = refine_mask(image, content_dict["mask"], device=device, return_info=True, mode=mode)
    if verbose:
        for item in report["vocabulary"]:
            print(f"[Semantic Clustering] {item['target']} ({item['seconds']:.2f}s) "
                  f"{', '.join(item['words']) or '(empty)'}", flush=True)
        print(f"[Semantic Clustering] groups {report['groups_before']} -> {report['groups_after']} | "
              f"base={report['first_pass']} | extra={report['extra_search'] or '-'} | "
              f"decision={report['decision']}", flush=True)
    return {**content_dict, "mask": mask}
