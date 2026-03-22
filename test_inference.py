import json
import fitz  # pymupdf
from PIL import Image
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification
import torch

# ---- CONFIG ----
PDF_PATH = "report.pdf"       # change to your actual pdf filename
JSON_PATH = "report.json"     # change to your actual json filename
PAGE_NUMBER = 1               # we start with page 1
# ----------------

# Load the JSON
with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Get page dimensions for normalization
page_meta = next(p for p in data["file"]["pages_meta"] if p["page"] == PAGE_NUMBER)
page_width = page_meta["width"]
page_height = page_meta["height"]

# Get all spans for page 1
spans = [s for s in data["spans"] if s["page"] == PAGE_NUMBER]

# Extract words and normalized bboxes
words = []
boxes = []

for span in spans:
    text = span["text"].strip()
    if not text:
        continue
    
    x0, y0, x1, y1 = span["bbox"]
    
    # Normalize to 0-1000
    norm_box = [
        int(x0 / page_width * 1000),
        int(y0 / page_height * 1000),
        int(x1 / page_width * 1000),
        int(y1 / page_height * 1000),
    ]
    
    words.append(text)
    boxes.append(norm_box)

print(f"Found {len(words)} spans on page {PAGE_NUMBER}")
print(f"First 5 words: {words[:5]}")
print(f"First 5 boxes: {boxes[:5]}")

# Render page as image using pymupdf
doc = fitz.open(PDF_PATH)
page = doc[PAGE_NUMBER - 1]  # fitz is 0-indexed
mat = fitz.Matrix(2, 2)  # 2x zoom for good quality
pix = page.get_pixmap(matrix=mat)
img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

print(f"Page image size: {img.size}")

# Load processor and model
print("Loading model...")
processor = LayoutLMv3Processor.from_pretrained("microsoft/layoutlmv3-base", apply_ocr=False)
model = LayoutLMv3ForTokenClassification.from_pretrained("microsoft/layoutlmv3-base")
model.eval()

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model.to(device)

# Prepare inputs
encoding = processor(
    img,
    words,
    boxes=boxes,
    return_tensors="pt",
    truncation=True,
    max_length=512
)

# Move inputs to GPU
encoding = {k: v.to(device) for k, v in encoding.items()}

print("Running model...")
with torch.no_grad():
    outputs = model(**encoding)

print(f"Output shape: {outputs.logits.shape}")
print("Success — the model processed your PDF page correctly")