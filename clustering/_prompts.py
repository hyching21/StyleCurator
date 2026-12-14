"""Generate detector terms from one uncropped image, without a fixed prompt bank."""
from contextlib import contextmanager
import gc
import os
import re
from time import perf_counter

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MAX_TOKENS = 32  # generator/caption.py
FORMAT = (
    " Return only a comma-separated list of short English singular noun phrases (1 to 3 words each). "
    "No colors, numbers, style, positions or explanations. Only name what is visible. If none, output NONE."
)
INSTRUCTIONS = {
    "content": (
        "Identify up to 9 distinct regions worth segmenting in this whole image. "
        "Name main objects, their clearly separable parts and large background surfaces. "
        "Include the whole subject as well as its parts. Prefer a general category name for each."
    ),
    "garment": "Name up to 4 specific upper garments actually worn by the main person. Only list clothing.",
    "building": "Name up to 4 types of whole buildings visible in the scene. Exclude building parts.",
    "animal": "Name up to 4 whole animals visible in the image. Exclude body parts and surroundings.",
}


def clean(text, truncated=False):
    """Accept open English labels, discard incomplete tails and format noise."""
    fields = re.split(r"[,;\n.|]+", text.lower().strip())
    if truncated:
        fields = fields[:-1]
    result = []
    for raw in fields:
        term = re.sub(r"^(?:[-*•\d)\s]+|(?:a|an|the)\s+)", "", raw.strip(" \t\"'[]\x60*"))
        term = re.sub(r"\s+", " ", term).strip(" \"'\x60*")
        if term in {"none", "nothing", "unknown", "no objects", "n/a", "no", "background", "foreground"}:
            continue
        if re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,2}", term) and term not in result:
            result.append(term)
    return result


class Vocabulary:
    def __init__(self, device):
        self.device = device
        self.history = []
        self.processor = None
        self.model = None

    def load(self):
        # Match generator/caption.py, using an offline, pinned snapshot.
        path = os.environ.get("STYLEGALLERY_QWEN", MODEL)
        opts = {"local_files_only": True}
        if path == MODEL:
            opts["revision"] = REVISION
        self.processor = AutoProcessor.from_pretrained(path, **opts)
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, **opts
        ).to(self.device).eval()

    @torch.no_grad()
    def generate(self, image, target):
        started = perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": INSTRUCTIONS[target] + FORMAT},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        output = self.model.generate(**inputs, do_sample=False, temperature=None, top_p=None,
                                     top_k=None, max_new_tokens=MAX_TOKENS)
        ids = output[0, inputs["input_ids"].shape[1]:].tolist()
        raw = self.processor.decode(ids, skip_special_tokens=True)
        truncated = len(ids) == MAX_TOKENS and ids[-1] not in self.processor.tokenizer.all_special_ids
        words = clean(raw, truncated)
        self.history.append(dict(target=target, raw=raw, words=words, truncated=truncated,
                                 tokens=len(ids), seconds=perf_counter()-started))
        return words


@contextmanager
def vocabulary(device):
    """One load per content image, retained only through the optional follow-up."""
    model = Vocabulary(device)
    devices = [device.index] if device.type == "cuda" else []
    started = perf_counter()
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode(False):
            model.load()
        model.load_seconds = perf_counter() - started
        yield model
    finally:
        model.model = model.processor = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
