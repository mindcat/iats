"""Fill en_label for alt-text challenges with a local ollama vision model.

    python label_images.py [--model qwen3.8:27b-mlx] [--limit N] [--redo]

Images never leave the machine (local ollama only; don't point this at a :cloud model, they are
server members' photos). Results are cached in data/en_labels.json keyed by challenge id, so runs
resume after interruption and build_dataset.py merges them into alt_text.jsonl / pairs.jsonl.
"""

import argparse
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
CACHE = os.path.join(DATA, "en_labels.json")
OLLAMA = "http://localhost:11434/api/chat"

PROMPT = (
    "Write alt text for this image, as you would for a screen reader user: one to three plain "
    "English sentences describing what is visibly in the image. Transcribe any short visible text "
    "in quotes. If it is a meme, comic or screenshot, say so and describe what it shows. Do not "
    "guess at identities of real people, do not speculate beyond what is visible, and output only "
    "the alt text."
)
MAX_SIDE = 1280


def as_jpeg_b64(path):
    """Downscaled JPEG via macOS sips; ollama doesn't take avif/webp and big PNGs are slow."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "img.jpg")
        subprocess.run(["sips", "-s", "format", "jpeg", "-Z", str(MAX_SIDE), path, "--out", out],
                       check=True, capture_output=True)
        with open(out, "rb") as f:
            return base64.b64encode(f.read()).decode()


def describe(model, image_paths):
    body = {
        "model": model,
        "stream": False,
        "think": False,
        "options": {"temperature": 0.2},
        "messages": [{"role": "user", "content": PROMPT,
                      "images": [as_jpeg_b64(os.path.join(DATA, p)) for p in image_paths]}],
    }
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["message"]["content"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8:27b-mlx")
    ap.add_argument("--limit", type=int, default=None, help="label at most N new challenges")
    ap.add_argument("--redo", action="store_true", help="ignore cached labels")
    args = ap.parse_args()

    cache = {}
    if os.path.exists(CACHE) and not args.redo:
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    with open(os.path.join(DATA, "alt_text.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    todo = [r for r in rows if r["images"] and r["id"] not in cache][: args.limit]
    print(f"{len(todo)} to label, {len(cache)} cached")

    for i, row in enumerate(todo, 1):
        t = time.time()
        try:
            label = describe(args.model, row["images"])
        except Exception as e:  # one unreadable image shouldn't stop the batch
            print(f"[{i}/{len(todo)}] {row['id']} failed: {e}")
            continue
        cache[row["id"]] = {"en_label": label, "model": args.model, "images": row["images"]}
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
        print(f"[{i}/{len(todo)}] #{row['number']} {time.time() - t:.1f}s  {label[:100]!r}")


if __name__ == "__main__":
    main()
