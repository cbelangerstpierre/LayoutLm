# convert_to_layoutlm.py
# Goal: Label Studio export JSON → LayoutLMv3 training dataset with chunking
# Run: python convert_to_layoutlm.py

import json
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────────────────────────
LABELSTUDIO_EXPORT = "data/labelstudio/export/project-2-at-2026-03-18-23-44-29bc1c4e.json"
PARSERS_FOLDER     = "parsers"
OUTPUT_FILE        = "data/training/layoutlm_dataset.json"
ZOOM               = 2.0
CHUNK_SIZE         = 150
CHUNK_OVERLAP      = 50

INSURER_TO_PARSER = {
    "canadavie":  "report-canadavie.parser.json",
    "empirevie":  "report-empirevie.parser.json",
    "manuvie":    "report-manuvie.parser.json",
    "rbc":        "report-rbc.parser.json",
}
# ─────────────────────────────────────────────────────────────────────────────

def bbox_overlap(a, b):
    ix0 = max(a[0], b[0]); iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2]); iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0); ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(1e-6, (a[2]-a[0]) * (a[3]-a[1]))
    return inter / area_a

def pct_to_pdf(x_pct, y_pct, w_pct, h_pct, img_w, img_h, zoom):
    px0 = (x_pct / 100) * img_w
    py0 = (y_pct / 100) * img_h
    px1 = px0 + (w_pct / 100) * img_w
    py1 = py0 + (h_pct / 100) * img_h
    return [px0/zoom, py0/zoom, px1/zoom, py1/zoom]

def normalize_box(box, page_width, page_height):
    x0, y0, x1, y1 = box
    return [
        int(x0 / page_width  * 1000),
        int(y0 / page_height * 1000),
        int(x1 / page_width  * 1000),
        int(y1 / page_height * 1000),
    ]

def make_chunks(words, boxes, labels, chunk_size, overlap):
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append({
            "words":  words[start:end],
            "boxes":  boxes[start:end],
            "labels": labels[start:end],
            "start":  start,
        })
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks

def convert():
    export = json.loads(Path(LABELSTUDIO_EXPORT).read_text(encoding="utf-8"))

    parsers = {}
    for insurer, fname in INSURER_TO_PARSER.items():
        p = Path(PARSERS_FOLDER) / fname
        if p.exists():
            parsers[insurer] = json.loads(p.read_text(encoding="utf-8"))
        else:
            print(f"WARNING: parser not found for {insurer} at {p}")

    dataset = []

    for task in export:
        image_url = task["data"]["image"]
        parts = image_url.replace("http://localhost:8081/", "").split("/")
        if len(parts) != 2:
            print(f"WARNING: unexpected image URL format: {image_url}")
            continue

        insurer = parts[0]
        try:
            pageno = int(parts[1].replace("page_", "").replace(".png", ""))
        except ValueError:
            print(f"WARNING: could not parse page number from {image_url}")
            continue

        if insurer not in parsers:
            print(f"WARNING: no parser data for insurer {insurer}")
            continue

        parser_data = parsers[insurer]
        page_meta = next(
            (p for p in parser_data["file"]["pages_meta"] if p["page"] == pageno), None
        )
        if not page_meta:
            print(f"WARNING: no page meta for {insurer} page {pageno}")
            continue

        page_width  = page_meta["width"]
        page_height = page_meta["height"]
        page_tokens = [t for t in parser_data["tokens"] if t["page"] == pageno]
        if not page_tokens:
            print(f"WARNING: no tokens for {insurer} page {pageno}")
            continue

        annotations = task.get("annotations", [])
        if not annotations:
            continue
        result = annotations[0].get("result", [])
        if not result:
            continue

        words, boxes, labels = [], [], []

        for ann in result:
            v = ann["value"]
            label = v["rectanglelabels"][0]
            img_w = ann["original_width"]
            img_h = ann["original_height"]

            ann_bbox = pct_to_pdf(
                v["x"], v["y"], v["width"], v["height"],
                img_w, img_h, ZOOM
            )

            best_tok, best_score = None, 0.0
            for tok in page_tokens:
                score = bbox_overlap(ann_bbox, tok["bbox"])
                if score > best_score:
                    best_score = score
                    best_tok = tok

            text = best_tok["text"] if (best_tok and best_score >= 0.1) else "?"
            words.append(text)
            boxes.append(normalize_box(ann_bbox, page_width, page_height))
            labels.append(label)

        chunks = make_chunks(words, boxes, labels, CHUNK_SIZE, CHUNK_OVERLAP)

        for i, chunk in enumerate(chunks):
            dataset.append({
                "id":      f"{insurer}_page{pageno}_chunk{i}",
                "insurer": insurer,
                "page":    pageno,
                "chunk":   i,
                "image":   image_url,
                "words":   chunk["words"],
                "boxes":   chunk["boxes"],
                "labels":  chunk["labels"],
            })

        non_o = sum(1 for l in labels if l != "O")
        print(f"  {insurer} page {pageno:>3} → {len(words)} tokens, {non_o} labeled, {len(chunks)} chunks")

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_FILE).write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"\nDone — {len(dataset)} chunks written to {OUTPUT_FILE}")

if __name__ == "__main__":
    convert()