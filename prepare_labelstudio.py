# prepare_labelstudio.py
# Goal: convert parser JSON + page images → Label Studio import file
# Run: python prepare_labelstudio.py

import json
import uuid
from pathlib import Path
from PIL import Image

# ── CONFIG ────────────────────────────────────────────────────────────────────
INSURER      = "rbc"  # change to your insurer: canadavie, empirevie, manuvie, rbc
PARSER_JSON  = "parsers/report-" + INSURER + ".parser.json"
PAGES_FOLDER = "pages/" + INSURER
OUTPUT_FILE  = "data/labelstudio/" + INSURER + "/label-" + INSURER + ".json"
ZOOM         = 2.0
# ─────────────────────────────────────────────────────────────────────────────

def make_label_studio_file():
    data = json.loads(Path(PARSER_JSON).read_text(encoding="utf-8"))
    tokens = data["tokens"]

    by_page = {}
    for tok in tokens:
        by_page.setdefault(tok["page"], []).append(tok)

    tasks = []

    for pageno, page_tokens in sorted(by_page.items()):
        image_file = Path(PAGES_FOLDER) / f"page_{pageno}.png"

        if not image_file.exists():
            print(f"  WARNING: image not found → {image_file}, skipping page {pageno}")
            continue

        img = Image.open(image_file)
        img_w, img_h = img.size

        # build Label Studio image URL directly (no separate fix script needed)
        abs_path = image_file.resolve().as_posix()
        image_url = f"http://localhost:8081/{INSURER}/page_{pageno}.png"

        result = []
        for tok in page_tokens:
            x0, y0, x1, y1 = tok["bbox"]

            px0 = x0 * ZOOM
            py0 = y0 * ZOOM
            px1 = x1 * ZOOM
            py1 = y1 * ZOOM

            x_pct      = (px0 / img_w) * 100
            y_pct      = (py0 / img_h) * 100
            width_pct  = ((px1 - px0) / img_w) * 100
            height_pct = ((py1 - py0) / img_h) * 100

            result.append({
                "id": str(uuid.uuid4()),
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "value": {
                    "x": round(x_pct, 4),
                    "y": round(y_pct, 4),
                    "width": round(width_pct, 4),
                    "height": round(height_pct, 4),
                    "rotation": 0,
                    "text": [tok["text"]],
                    "rectanglelabels": ["O"],
                }
            })

        tasks.append({
            "data": {
                "image": image_url,
                "page": pageno,
            },
            "annotations": [{"result": result}]
        })

        print(f"  page {pageno:>3} → {len(result)} tokens")

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_FILE).write_text(json.dumps(tasks, indent=2), encoding="utf-8")
    print(f"\nDone — {len(tasks)} pages written to {OUTPUT_FILE}")

if __name__ == "__main__":
    make_label_studio_file()