"""Stream-download WikiArt (HF huggan/wikiart, 81,444 paintings, 72 parquet shards / ~34 GB) as small JPEGs.

One shard at a time: download (~500 MB) -> save every image resized to long side --size as JPEG -> delete
the shard. Peak disk use ~1 GB; final ~4-5 GB of images + meta.csv. Resumable: shards already listed in
done_shards.txt are skipped, so just rerun the same command after an interruption.

Output (in --out):
  images/<style>/<id>.jpg   id = global row index "s<shard>_<row>"
  meta.csv                  id,path,style,genre,artist,width,height  (path relative to --out)
  done_shards.txt           finished shard files

Usage:
  python experiments/rag/download_wikiart.py \
      --out data/wikiart [--size 512] [--shards 0-3]
"""
import argparse
import csv
import io
import json
import os
import time

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, HfApi
from PIL import Image

REPO = "huggan/wikiart"


def label_names(cache_dir):
    p = hf_hub_download(REPO, "dataset_infos.json", repo_type="dataset", cache_dir=cache_dir)
    feats = list(json.load(open(p)).values())[0]["features"]
    return {k: feats[k]["names"] for k in ("style", "genre", "artist")}


def parse_range(s, n):
    if not s:
        return list(range(n))
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(a):
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_shard_tmp")  # shards land here and are deleted after extraction
    names = label_names(tmp)
    shards = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
    done_f = os.path.join(a.out, "done_shards.txt")
    done = set(open(done_f).read().split()) if os.path.isfile(done_f) else set()
    meta_f = os.path.join(a.out, "meta.csv")
    if os.path.isfile(meta_f):  # drop rows of a shard that was interrupted mid-extraction (it will be redone)
        done_ids = {f"s{int(s.split('-')[1]):02d}_" for s in done}
        rows = list(csv.reader(open(meta_f)))
        keep = [rows[0]] + [r for r in rows[1:] if r[0][:4] in done_ids]
        if len(keep) != len(rows):
            csv.writer(open(meta_f, "w", newline="")).writerows(keep)
    new_meta = not os.path.isfile(meta_f)
    meta = open(meta_f, "a", newline="")
    w = csv.writer(meta)
    if new_meta:
        w.writerow(["id", "path", "style", "genre", "artist", "width", "height"])

    todo = [shards[i] for i in parse_range(a.shards, len(shards))]
    for k, sh in enumerate(todo):
        if sh in done:
            continue
        t0 = time.time()
        si = int(sh.split("-")[1])
        for attempt in range(5):
            try:
                path = hf_hub_download(REPO, sh, repo_type="dataset", cache_dir=tmp)
                break
            except Exception as e:  # network hiccup -> retry
                print(f"retry {sh} ({e})", flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            raise SystemExit(f"failed to download {sh}")
        t1 = time.time()
        table = pq.read_table(path)
        cols = {c: table.column(c).to_pylist() for c in ("style", "genre", "artist")}
        imgs = table.column("image")
        n = 0
        for r in range(table.num_rows):
            style = names["style"][cols["style"][r]]
            im = Image.open(io.BytesIO(imgs[r]["bytes"].as_py())).convert("RGB")
            im.thumbnail((a.size, a.size), Image.LANCZOS)
            rid = f"s{si:02d}_{r:05d}"
            rel = os.path.join("images", style, rid + ".jpg")
            os.makedirs(os.path.join(a.out, "images", style), exist_ok=True)
            im.save(os.path.join(a.out, rel), quality=90)
            w.writerow([rid, rel, style, names["genre"][cols["genre"][r]], names["artist"][cols["artist"][r]],
                        im.width, im.height])
            n += 1
        meta.flush()
        del table, imgs
        os.remove(os.path.realpath(path))  # the blob; the snapshot symlink is harmless
        with open(done_f, "a") as f:
            f.write(sh + "\n")
        print(f"[{k + 1}/{len(todo)}] {sh}: {n} images, download {t1 - t0:.0f}s, extract {time.time() - t1:.0f}s",
              flush=True)
    meta.close()
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.environ.get("WIKIART_DIR", "data/wikiart"))
    p.add_argument("--size", type=int, default=512, help="long side of the saved JPEGs")
    p.add_argument("--shards", default="", help="e.g. '0-3' or '0,5,7' (default: all 72)")
    main(p.parse_args())
