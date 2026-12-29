"""Download once with python -m clustering.weights. Inference is offline."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "checkpoints.json").read_text(encoding="utf-8"))
SAM_FILE = "sam_vit_b_01ec64.pth"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/" + SAM_FILE


def locations():
    root = HERE.parent
    store = root / "pretrained_models" / "clustering"
    legacy = root / "segment-anything" / "ckpts" / SAM_FILE
    default_sam = legacy if legacy.is_file() else store / SAM_FILE
    dino = Path(os.environ.get("STYLEGALLERY_DINO", store / "grounding")).expanduser()
    sam = Path(os.environ.get("STYLEGALLERY_SAM", default_sam)).expanduser()
    return dino, sam


def _check(path, digest):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m clustering.weights")
    h = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024**2), b""):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f"Unexpected SHA-256 for {path}. Check the model revision or set "
                         "STYLEGALLERY_DINO and STYLEGALLERY_SAM to the correct locations.")


def verify():
    dino, sam = locations()
    for name, digest in PINS["dino"].items():
        _check(dino / name, digest)
    _check(sam, PINS["sam"])
    return dino, sam


def _download(url, path, digest):
    if path.exists():
        _check(path, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        with urlopen(url, timeout=120) as response, tmp.open("wb") as dst:
            shutil.copyfileobj(response, dst, length=1024**2)
        _check(tmp, digest)
        if path.exists():
            _check(path, digest)
        else:
            tmp.replace(path)


def prepare_qwen(check):
    from huggingface_hub import snapshot_download
    from ._prompts import MODEL, REVISION

    # Honor the same local override as Vocabulary.load. No download during inference.
    folder = os.environ.get("STYLEGALLERY_QWEN")
    if not folder:
        folder = snapshot_download(repo_id=MODEL, revision=REVISION, local_files_only=check,
                                   allow_patterns=["*.json", "merges.txt", "model.safetensors"])
    root = Path(folder)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.json",
                 "preprocessor_config.json", "video_preprocessor_config.json", "generation_config.json",
                 "vocab.json", "merges.txt"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    _check(root / "model.safetensors", "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only check files already on disk")
    parser.add_argument("--fixed", action="store_true", help="Fixed-term mode only: skip Qwen3-VL")
    args = parser.parse_args()
    if not args.check:
        dino, sam = locations()
        base = f"https://huggingface.co/{PINS['repo']}/resolve/{PINS['revision']}/"
        for name, digest in PINS["dino"].items():
            _download(base + name, dino / name, digest)
        _download(SAM_URL, sam, PINS["sam"])
    for path in verify():
        print(f"Verified {path}")
    if not args.fixed:
        print(f"Verified {prepare_qwen(args.check)}")
