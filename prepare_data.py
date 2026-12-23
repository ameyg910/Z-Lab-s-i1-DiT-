import argparse
import io
import json
import os
import struct
import tempfile

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, PngImagePlugin

PngImagePlugin.MAX_TEXT_CHUNK = 64 * 1024 * 1024

SOURCES = { 
    "imagenet22k": "i1-datasets/i1-imagenet22k-512-resolution-1m-tfrecord",
    "pexels": "i1-datasets/i1-pexels-512-resolution-1m-tfrecord",
    "places365": "i1-datasets/i1-places365-challenge2016-512-resolution-1m-tfrecord",
    "midjourneyv6": "i1-datasets/i1-midjourneyv6-512-resolution-1m-tfrecord",
    "fluxreason": "i1-datasets/i1-fluxreason-512-resolution-1m-tfrecord",
    "gptedit": "i1-datasets/i1-gptedit-512-resolution-1m-tfrecord",
    "textatlas": "i1-datasets/i1-textatlas-512-resolution-1m-tfrecord",
    "rendered_text": "i1-datasets/i1-rendered_text-512-resolution-1m-tfrecord",
}


def read_tfrecord(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            (n,) = struct.unpack("<Q", head[:8])
            data = f.read(n)
            f.read(4)                               
            yield data


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def _fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, v


def parse_example(rec):
    """Returns {feature_name: [bytes, ...]} for bytes_list features."""
    out = {}
    for n1, features in _fields(rec):                 
        if n1 != 1:
            continue
        for n2, entry in _fields(features):         
            if n2 != 1:
                continue
            key, feat = None, b""
            for n3, v in _fields(entry):
                if n3 == 1:
                    key = v.decode()
                elif n3 == 2:
                    feat = v
            vals = []
            for n4, lst in _fields(feat):            
                if n4 == 1:
                    vals += [v for n5, v in _fields(lst) if n5 == 1]
            out[key] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--budget_gb", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    api = HfApi()
    per_source = args.budget_gb * 1e9 / len(SOURCES)
    os.makedirs(args.out, exist_ok=True)
    index = open(os.path.join(args.out, "index.jsonl"), "w")

    for name, repo in SOURCES.items():
        try:
            shards = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if ".tfrecord" in f)
        except Exception as e:  
            print(f"skipping {name}: {e}")
            continue
        os.makedirs(os.path.join(args.out, name), exist_ok=True)
        used, count = 0, 0
        for shard in shards:
            if used >= per_source:
                break
            with tempfile.TemporaryDirectory() as tmp:
                path = hf_hub_download(repo, shard, repo_type="dataset", local_dir=tmp)
                for rec in read_tfrecord(path):
                    if used >= per_source:
                        break
                    ex = parse_example(rec)
                    caps = [c.decode("utf-8", "ignore") for c in ex.get("caption", []) if c.strip()]
                    if not ex.get("image") or not caps:
                        continue
                    try:
                        img = Image.open(io.BytesIO(ex["image"][0])).convert("RGB")
                    except Exception:
                        continue
                    w, h = img.size                  
                    m = min(w, h)
                    img = img.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
                    img = img.resize((args.size, args.size), Image.BICUBIC)
                    rel = f"{name}/{count:07d}.jpg"
                    img.save(os.path.join(args.out, rel), quality=92)
                    used += os.path.getsize(os.path.join(args.out, rel))
                    index.write(json.dumps({"path": rel, "source": name, "captions": caps}) + "\n")
                    count += 1
        print(f"{name:14s} {count:6d} images  {used / 1e9:.2f} GB")
    index.close()


if __name__ == "__main__":
    main()