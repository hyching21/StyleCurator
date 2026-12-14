"""Name the object in a content crop with a small open-weight vision-language model."""
import gc
import re

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
MAX_WORDS = 10
INSTRUCTION = (
    "What is the main subject of this image: which person, animal or thing? Answer with one short English noun "
    "phrase that only names it, for example \"a bicycle\" or \"a horse and a cart\". "
    f"Use at most {MAX_WORDS} words and no adjectives. Do not mention colors, clothing, hair, facial details, actions, "
    "background, lighting, composition or art style.")


_COLOR = (r"(?:(?:light|dark|bright|pale)[ -])?(?:red|orange|yellow|green|blue|purple|violet|pink|brown|black|white|"
          r"gray|grey|golden|silver|beige|blonde?)")
# color words in front of a noun; "an orange on a table" keeps its orange
COLORS = re.compile(rf"\b{_COLOR}(?:(?:,? and |, | |-){_COLOR})* (?!(?:and|or|with|in|on|of|at|by|near|next)\b)", re.I)


def clean(text):
    """First line without quotes, final punctuation and color words, cut to MAX_WORDS."""
    line = (text.strip().splitlines() or [""])[0].strip(" \"'`*.,;:!")
    plain = COLORS.sub("", line)
    if plain != line:
        plain = re.sub(r"\ban?(?= (\w))", lambda m: "an" if m[1].lower() in "aeiou" else "a", plain)
    return " ".join(plain.split()[:MAX_WORDS]).rstrip(" ,;:")


def describe(crop):
    """Return a short object phrase for a PIL crop. The model is loaded for this call only."""
    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    messages = [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": INSTRUCTION}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(**inputs, do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=32)
    text = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    phrase = clean(text)
    if not phrase:
        raise RuntimeError("the vision-language model returned no description: give --prompt")
    return phrase
