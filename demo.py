"""Local playground for the trained models: text translation and sitelen pona photos.

Photo path: YOLO glyph/cartouche boxes -> 28x28 crops -> glyph CNN -> heuristic reading
order -> toki pona text -> translator. Runs on PyTorch checkpoints (CoreML needs macOS).

    cd tp-mt && uv run --with gradio --with ultralytics python ../demo.py            # web UI
    cd tp-mt && uv run --with gradio --with ultralytics python ../demo.py --cli      # stdin
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("tp-mt", "glyph-seg", "ocr-demo"):
    sys.path.insert(0, os.path.join(HERE, sub))

# v2 runs (context + names) first when present; merged checkpoints load directly, run dirs via eval_mt.load_run
RUNS = {k: v for k, v in {"v2c-1.5b": "tp-mt/runs/v2c-1.5b-align/merged", "v2c-0.5b-align": "tp-mt/runs/v2c-0.5b-align",
                          "v2-0.5b-align": "tp-mt/runs/v2-0.5b-align", "v2-1.5b-align": "tp-mt/runs/v2-1.5b-align",
                          "0.5b-align": "tp-mt/runs/qwen2.5-0.5b-align/merged",
                          "1.5b": "tp-mt/runs/qwen2.5-1.5b/merged"}.items()
        if os.path.exists(os.path.join(HERE, v, "run.json" if not v.endswith("merged") else "tp_vocab.json"))}
DEFAULT_RUN = next(iter(RUNS))
DETECTOR = "glyph-seg/runs/detect/glyphs/weights/best.pt"
CLASSIFIER = "ocr-demo/models/99.63%-v2-135c-10-20-09:20.pth"
CLASS_MAPPING = "ocr-demo/data/class_mapping.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_cache = {}


def translator(name):
    if name not in _cache:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import mt_data
        path = os.path.join(HERE, RUNS[name])
        if not os.path.exists(os.path.join(path, "tp_vocab.json")):
            from eval_mt import load_run
            _cache[name] = load_run(path, device=DEVICE)
            return _cache[name]
        dtype = torch.bfloat16 if DEVICE == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(DEVICE).eval()
        with open(os.path.join(path, "tp_vocab.json")) as f:
            system = json.load(f).get("system", mt_data.SYSTEM_V1)
        _cache[name] = (model, mt_data.ChatEncoder(AutoTokenizer.from_pretrained(path), system=system))
    return _cache[name]


def parse_names(text):
    """'English = toki pona' lines -> [(en, tok)]."""
    out = []
    for line in (text or "").splitlines():
        if "=" in line:
            en, tok = (x.strip() for x in line.split("=", 1))
            if en and tok:
                out.append((en, tok))
    return out


def translate(text, src, tgt, model_name=None, names="", context=True):
    """Line by line; v2 runs see the two previous lines (source + own output) and the name table."""
    from build_v2 import window_example
    from eval_mt import generate, translate as run
    import names_post
    model_name = model_name or DEFAULT_RUN
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    model, encoder = translator(model_name)
    if not model_name.startswith("v2"):
        return "\n".join(run(model, encoder, src, tgt, lines))
    glossary = parse_names(names)
    if src == "en":
        known = {en for en, _ in glossary}
        glossary += [g for g in names_post.document_glossary(" ".join(lines)) if g[0] not in known]
    done = []
    for line in lines:
        ctx = done[-2:] if context else []
        used = [(en, tok) for en, tok in glossary if (en if src == "en" else tok.split()[-1]) in line]
        ex = window_example(src, tgt, [{src: line, tgt: ""}], ctx, used)
        hyp = generate(model, encoder, [ex], tgt == "tok")[0]
        if glossary:
            hyp, _ = names_post.enforce(hyp, [tok if tgt == "tok" else en for en, tok in glossary])
        done.append({src: line, tgt: hyp})
    return "\n".join(d[tgt] for d in done)


# ---------------------------------------------------------------- photos

def vision():
    if "vision" not in _cache:
        from ultralytics import YOLO
        from train import SitelenPonaCNNv2
        with open(os.path.join(HERE, CLASS_MAPPING)) as f:
            words = [v["word"] for _, v in sorted(json.load(f).items(), key=lambda kv: int(kv[0]))]
        cnn = SitelenPonaCNNv2(len(words))
        cnn.load_state_dict(torch.load(os.path.join(HERE, CLASSIFIER), map_location="cpu"))
        _cache["vision"] = (YOLO(os.path.join(HERE, DETECTOR)), cnn.eval(), words)
    return _cache["vision"]


def fit_to_canvas(img, max_dim=24, size=28):
    """generate_dataset.fit_to_canvas(center=True) without its font dependencies."""
    bbox = img.getbbox()
    if not bbox:
        return None
    img = img.crop(bbox)
    scale = max_dim / max(img.size)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    out = Image.new("L", (size, size), 0)
    out.paste(img.resize((w, h), Image.Resampling.BILINEAR), ((size - w) // 2, (size - h) // 2))
    return np.array(out)


def glyph_tensor(gray, box):
    """Crop -> white ink on black, fitted into 24px of a 28x28 canvas (generate_dataset.clean_render style)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    pad = max(2, int(0.06 * max(x1 - x0, y1 - y0)))
    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].astype(np.float32)
    border = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    bg = np.median(border)
    ink = np.percentile(crop, 5 if bg > crop.mean() else 95)
    arr = np.clip((crop - bg) / (ink - bg + 1e-6), 0, 1)
    arr[arr < 0.25] = 0  # paper texture / shading
    out = fit_to_canvas(Image.fromarray((arr * 255).astype(np.uint8)))
    return None if out is None else torch.from_numpy(out).float()[None] / 255.0


def cartouche_name(words):
    # acrophony: first letter of each glyph
    return "".join(w[0] for w in words).capitalize()


def detect(yolo, image, conf, long_side=None, tile=640, overlap=160):
    """YOLO boxes in original pixel coordinates.

    The detector saw 640px scenes with ~30-40px glyphs; a phone photo of a page squeezed into
    640px leaves ~5px glyphs, so large images are resized to `long_side` and scanned in tiles.
    """
    import torchvision
    if long_side is None or max(image.size) <= tile:
        res = yolo.predict(image, imgsz=tile, conf=conf, max_det=600, verbose=False)[0]
        return res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)
    scale = long_side / max(image.size)
    small = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    step = tile - overlap
    xs = list(range(0, max(1, small.width - overlap), step))
    ys = list(range(0, max(1, small.height - overlap), step))
    tiles = [(x, y) for y in ys for x in xs]
    all_boxes, all_scores, all_cls = [], [], []
    for k in range(0, len(tiles), 16):
        batch = tiles[k:k + 16]
        crops = [small.crop((x, y, x + tile, y + tile)) for x, y in batch]
        for (x, y), res in zip(batch, yolo.predict(crops, imgsz=tile, conf=conf, max_det=600, verbose=False)):
            b = res.boxes.xyxy.cpu().numpy()
            # drop boxes cut by an interior tile edge; the overlapping tile sees them whole
            edge = 4
            cut = (((b[:, 0] < edge) & (x > 0)) | ((b[:, 1] < edge) & (y > 0))
                   | ((b[:, 2] > tile - edge) & (x + tile < small.width))
                   | ((b[:, 3] > tile - edge) & (y + tile < small.height)))
            all_boxes.append(b[~cut] + [x, y, x, y])
            all_scores.append(res.boxes.conf.cpu().numpy()[~cut])
            all_cls.append(res.boxes.cls.cpu().numpy().astype(int)[~cut])
    boxes = torch.from_numpy(np.concatenate(all_boxes)).float()
    scores = torch.from_numpy(np.concatenate(all_scores)).float()
    cls = np.concatenate(all_cls)
    keep = torchvision.ops.batched_nms(boxes, scores, torch.from_numpy(cls), 0.5).numpy()
    return boxes.numpy()[keep] / scale, cls[keep]


def _inside(d, c):
    return abs(d["x"] - c["x"]) < c["w"] / 2 and abs(d["y"] - c["y"]) < c["h"] / 2


def tighten_cartouche(c, members, pad=1.4):
    """On curved or tilted pages the cartouche box can be ~2 glyphs tall, which both splits it
    from its line (size gating) and derails row tracing; resize it to its glyphs' line height."""
    if not members:
        return
    h = pad * float(np.median([m["h"] for m in members]))
    if h < c["h"]:
        c["y"], c["h"] = float(np.median([m["y"] for m in members])), h


def page_order(regions):
    """Regions in reading order for a book spread: x-overlapping columns (pages) left to right."""
    cols = []
    for r in sorted(regions, key=lambda r: r["bbox"][0]):
        x0, x1 = r["bbox"][0], r["bbox"][2]
        if cols and x0 < cols[-1]["x1"]:
            cols[-1]["x1"] = max(cols[-1]["x1"], x1)
            cols[-1]["regions"].append(r)
        else:
            cols.append({"x1": x1, "regions": [r]})
    return [r for col in cols for r in sorted(col["regions"], key=lambda r: r["bbox"][1])]


def read_photo(image, conf=0.25, long_side=None, min_glyphs=1):
    from heuristic_grouping import group
    yolo, cnn, words = vision()
    if long_side is None and max(image.size) > 1280:
        long_side = 2560  # puts body text of a phone photo of a book page near training glyph size
    image = image.convert("RGB")
    gray = np.asarray(image.convert("L"))
    boxes, cls = detect(yolo, image, conf, long_side)

    dets, crops = [], []
    for b, c in zip(boxes, cls):
        d = {"x": float(b[0] + b[2]) / 2, "y": float(b[1] + b[3]) / 2, "w": float(b[2] - b[0]),
             "h": float(b[3] - b[1]), "cartouche": bool(c == 1), "glyph_id": None, "box": b}
        if not d["cartouche"]:
            t = glyph_tensor(gray, b)
            if t is None:
                continue
            crops.append((len(dets), t))
        dets.append(d)
    reject = words.index("not_sitelen_pona")
    cartouches = [d for d in dets if d["cartouche"]]
    if crops:
        with torch.no_grad():
            probs = cnn(torch.stack([t for _, t in crops])).softmax(1)
        for (i, _), p in zip(crops, probs):
            d = dets[i]
            if any(_inside(d, c) for c in cartouches):
                p = p.clone()
                p[reject] = 0  # anything inside a cartouche is a glyph
                p /= p.sum()
            k = int(p.argmax())
            d["glyph_id"], d["p"] = k, float(p[k])
    keep = [d for d in dets if d["cartouche"] or d["glyph_id"] != reject]
    for c in cartouches:
        tighten_cartouche(c, [d for d in keep if not d["cartouche"] and _inside(d, c)])

    out_lines = []
    for region in page_order(group(keep)["regions"]):
        ps = [keep[g["det"]]["p"] for para in region["paragraphs"] for line in para["lines"] for g in line
              if g["glyph_id"] is not None]
        # illustrations yield scattered, uncertain "glyphs"; real text comes in confident runs
        if len(ps) < min_glyphs or np.mean(ps) < 0.9:
            continue
        for para in region["paragraphs"]:
            for line in para["lines"]:
                tokens, name, current = [], [], None
                for g in line:
                    if g.get("cartouche") != current and name:
                        tokens.append(cartouche_name(name))
                        name = []
                    current = g.get("cartouche")
                    if g["glyph_id"] is None:
                        continue
                    (name if g["in_cartouche"] else tokens).append(words[g["glyph_id"]])
                if name:
                    tokens.append(cartouche_name(name))
                if tokens:
                    out_lines.append(" ".join(tokens))

    draw = ImageDraw.Draw(image)
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        if d["cartouche"]:
            draw.rectangle([x0, y0, x1, y1], outline=(30, 120, 255), width=2)
            continue
        rejected = d["glyph_id"] == reject
        draw.rectangle([x0, y0, x1, y1], outline=(200, 40, 40) if rejected else (20, 160, 60), width=2)
        if d["glyph_id"] is not None:
            draw.text((x0, max(0, y0 - 11)), f"{words[d['glyph_id']]} {d['p']:.2f}", fill=(200, 0, 120))
    return image, "\n".join(out_lines)


def photo_pipeline(image, model_name, conf, names=""):
    if image is None:
        return None, "", ""
    annotated, tp = read_photo(image, conf, min_glyphs=3)
    return annotated, tp, translate(tp, "tok", "en", model_name, names) if tp else "(no glyphs read)"


# ---------------------------------------------------------------- front ends

def ui():
    import gradio as gr
    langs = [("toki pona", "tok"), ("English", "en")]
    with gr.Blocks(title="ilo ante toki") as app:
        model = gr.Radio(list(RUNS), value=DEFAULT_RUN, label="translator")
        names = gr.Textbox(lines=3, label="names (optional, one per line: English = toki pona, e.g. Dorothy = jan Towesi)")
        with gr.Tab("Text"):
            with gr.Row():
                src = gr.Dropdown(langs, value="en", label="from")
                tgt = gr.Dropdown(langs, value="tok", label="to")
            text = gr.Textbox(lines=5, label="input (one sentence per line)")
            out = gr.Textbox(lines=5, label="output")
            gr.Button("Translate").click(lambda t, s, g, m, n: translate(t, s, g, m, n), [text, src, tgt, model, names], out)
        with gr.Tab("Photo"):
            with gr.Row():
                img = gr.Image(type="pil", label="sitelen pona photo")
                annotated = gr.Image(label="detections (green glyph, red rejected, blue cartouche)")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="detector confidence")
            tp = gr.Textbox(label="read as toki pona")
            en = gr.Textbox(label="English")
            gr.Button("Read + translate").click(photo_pipeline, [img, model, conf, names], [annotated, tp, en])
    return app


def cli(model_name):
    print("lines: '<src> <tgt> text' e.g. 'en tok I like cats', or 'img path/to/photo.jpg'", file=sys.stderr)
    for line in sys.stdin:
        cmd, _, rest = line.strip().partition(" ")
        if cmd == "img":
            annotated, tp = read_photo(Image.open(rest), min_glyphs=3)
            path = os.path.splitext(rest)[0] + ".annotated.png"
            annotated.save(path)
            print(f"[{path}]\ntok: {tp}\nen:  {translate(tp, 'tok', 'en', model_name) if tp else '-'}")
        elif cmd:
            tgt, _, text = rest.partition(" ")
            print(translate(text, cmd, tgt, model_name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--model", choices=list(RUNS), default=DEFAULT_RUN)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    if args.cli:
        cli(args.model)
    else:
        ui().launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
