# test_layoutlm.py
import json
import torch
from pathlib import Path
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_PATH    = "data/model"
PARSER_JSON   = "parsers/report-canadavie.parser.json"
PAGES_FOLDER  = "pages/canadavie"
PAGE_NUMBER   = 45
CHUNK_SIZE    = 150
CHUNK_OVERLAP = 50
# ─────────────────────────────────────────────────────────────────────────────

def normalize_box(box, page_width, page_height):
    x0, y0, x1, y1 = box
    return [
        int(x0 / page_width  * 1000),
        int(y0 / page_height * 1000),
        int(x1 / page_width  * 1000),
        int(y1 / page_height * 1000),
    ]

def make_chunks(words, boxes, chunk_size, overlap):
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append({
            "words": words[start:end],
            "boxes": boxes[start:end],
            "start": start,
            "end":   end,
        })
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


def predict_page(
    parser_json: str,
    pages_folder: str,
    page_number: int,
    model_path: str = MODEL_PATH,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
):
    """
    Run the model on one page and return a list of dicts:
      [{"word": str, "label": str, "bbox": [x0,y0,x1,y1], "page": int}, ...]
    bbox is in original PDF coordinates (not normalized).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    processor = LayoutLMv3Processor.from_pretrained(model_path, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(model_path)
    model.to(device)
    model.eval()

    data = json.loads(Path(parser_json).read_text(encoding="utf-8"))
    page_meta = next(p for p in data["file"]["pages_meta"] if p["page"] == page_number)
    page_width  = page_meta["width"]
    page_height = page_meta["height"]

    tokens = [t for t in data["tokens"] if t["page"] == page_number]
    words, boxes, raw_bboxes = [], [], []
    for tok in tokens:
        x0, y0, x1, y1 = tok["bbox"]
        words.append(tok["text"])
        boxes.append(normalize_box([x0, y0, x1, y1], page_width, page_height))
        raw_bboxes.append(tok["bbox"])  # keep original PDF coords

    image = Image.open(Path(pages_folder) / f"page_{page_number}.png").convert("RGB")

    final_preds = ["O"] * len(words)
    id2label = model.config.id2label
    chunks = make_chunks(words, boxes, chunk_size, chunk_overlap)
    half_overlap = chunk_overlap // 2

    for chunk in chunks:
        encoding = processor(
            image,
            chunk["words"],
            boxes=chunk["boxes"],
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        word_ids = encoding.encodings[0].word_ids
        encoding = {k: v.to(device) for k, v in encoding.items()}

        with torch.no_grad():
            outputs = model(**encoding)

        predictions = outputs.logits.argmax(-1).squeeze().tolist()

        seen = {}
        for idx, word_id in enumerate(word_ids):
            if word_id is None:
                continue
            if word_id not in seen:
                seen[word_id] = True
                global_idx = chunk["start"] + word_id
                if global_idx >= len(final_preds):
                    continue
                is_first = chunk["start"] == 0
                is_last  = chunk["end"] == len(words)
                in_left_overlap  = (not is_first) and word_id < half_overlap
                in_right_overlap = (not is_last)  and word_id >= (len(chunk["words"]) - half_overlap)
                if not in_left_overlap and not in_right_overlap:
                    final_preds[global_idx] = id2label.get(predictions[idx], "O")

    # build result with original PDF bboxes
    result = []
    for word, label, bbox in zip(words, final_preds, raw_bboxes):
        result.append({
            "word":  word,
            "label": label,
            "bbox":  bbox,
            "page":  page_number,
        })

    return result


def main():
    predictions = predict_page(
        parser_json  = PARSER_JSON,
        pages_folder = PAGES_FOLDER,
        page_number  = PAGE_NUMBER,
    )

    print(f"\n=== Predictions for page {PAGE_NUMBER} ({len(predictions)} words) ===\n")
    for p in predictions:
        if p["label"] != "O":
            print(f"  {p['word']:<30} → {p['label']:<30} bbox={p['bbox']}")


if __name__ == "__main__":
    main()