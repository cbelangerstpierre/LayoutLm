# train_layoutlm.py
# Goal: fine-tune LayoutLMv3 on your annotated commission report pages
# Run: python train_layoutlm.py

import json
import torch
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from transformers import (
    LayoutLMv3Processor,
    LayoutLMv3ForTokenClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASET_FILE   = "data/training/layoutlm_dataset.json"
PAGES_FOLDER   = "pages"
MODEL_OUTPUT   = "data/model"
BASE_MODEL     = "microsoft/layoutlmv3-base"

EPOCHS        = 20
BATCH_SIZE    = 1
GRAD_ACCUM    = 4
LEARNING_RATE = 2e-5
MAX_LENGTH    = 512
# ─────────────────────────────────────────────────────────────────────────────

# ── LABELS ───────────────────────────────────────────────────────────────────
LABELS = [
    "O",
    "B-POLICY_NUMBER",    "I-POLICY_NUMBER",
    "B-CLIENT_NAME",      "I-CLIENT_NAME",
    "B-ADVISOR_NAME",     "I-ADVISOR_NAME",
    "B-ADVISOR_CODE",     "I-ADVISOR_CODE",
    "B-CLIENT_CODE",      "I-CLIENT_CODE",
    "B-FIRM_NAME",        "I-FIRM_NAME",
    "B-FIRM_CODE",        "I-FIRM_CODE",
    "B-INSURER_NAME",     "I-INSURER_NAME",
    "B-PREMIUM_AMOUNT",   "I-PREMIUM_AMOUNT",
    "B-COMMISSION_RECEIVED", "I-COMMISSION_RECEIVED",
    "B-PAYMENT_AMOUNT",   "I-PAYMENT_AMOUNT",
    "B-BALANCE_DUE",      "I-BALANCE_DUE",
    "B-TRANSACTION_DATE", "I-TRANSACTION_DATE",
    "B-REPORT_DATE",      "I-REPORT_DATE",
    "B-REPORT_DATE_START","I-REPORT_DATE_START",
    "B-REPORT_DATE_END",  "I-REPORT_DATE_END",
    "B-SHARE_RATE",       "I-SHARE_RATE",
    "B-COMMISSION_RATE",  "I-COMMISSION_RATE",
    "B-CHARGEBACK_AMOUNT","I-CHARGEBACK_AMOUNT",
    "B-CHARGEBACK_RATE",  "I-CHARGEBACK_RATE",
    "B-TRAILER_COMMISSION","I-TRAILER_COMMISSION",
    "B-TRAILER_RATE",     "I-TRAILER_RATE",
    "B-BONUS_AMOUNT",     "I-BONUS_AMOUNT",
    "B-ISSUE_DATE",       "I-ISSUE_DATE",
    "B-PRODUCT_CODE",     "I-PRODUCT_CODE",
    "B-FUND_NUMBER",      "I-FUND_NUMBER",
    "B-CONTRACT_SUBCODE", "I-CONTRACT_SUBCODE",
    "B-OPERATION_TYPE", "I-OPERATION_TYPE",
]

LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

def get_bio_label(label, idx, words, labels):
    """Convert flat label to BIO format."""
    if label == "O":
        return "O"
    # check if previous token has same label
    if idx > 0 and labels[idx-1] == label:
        return f"I-{label}"
    return f"B-{label}"


# ── DATASET ──────────────────────────────────────────────────────────────────
class CommissionDataset(Dataset):
    def __init__(self, data, processor, pages_folder):
        self.data = data
        self.processor = processor
        self.pages_folder = Path(pages_folder)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        insurer = item["insurer"]
        page    = item["page"]
        words   = item["words"]
        boxes   = item["boxes"]
        flat_labels = item["labels"]

        # convert to BIO
        bio_labels = [
            get_bio_label(flat_labels[i], i, words, flat_labels)
            for i in range(len(flat_labels))
        ]
        label_ids = [LABEL2ID.get(l, 0) for l in bio_labels]

        # load page image
        img_path = self.pages_folder / insurer / f"page_{page}.png"
        image = Image.open(img_path).convert("RGB")

        # process
        encoding = self.processor(
            image,
            words,
            boxes=boxes,
            word_labels=label_ids,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt",
        )

        return {k: v.squeeze(0) for k, v in encoding.items()}


# ── TRAINING ─────────────────────────────────────────────────────────────────
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # load dataset
    data = json.loads(Path(DATASET_FILE).read_text(encoding="utf-8"))
    print(f"Loaded {len(data)} pages for training")

    # load processor and model
    print("Loading model...")
    processor = LayoutLMv3Processor.from_pretrained(BASE_MODEL, apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.to(device)

    dataset = CommissionDataset(data, processor, PAGES_FOLDER)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(dataloader) * EPOCHS // GRAD_ACCUM
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    print(f"Training {EPOCHS} epochs, {len(dataloader)} steps per epoch")
    print(f"Gradient accumulation: {GRAD_ACCUM} (effective batch size: {BATCH_SIZE * GRAD_ACCUM})")

    model.train()
    for epoch in range(EPOCHS):
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = outputs.loss / GRAD_ACCUM
            loss.backward()
            total_loss += outputs.loss.item()

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{EPOCHS} — loss: {avg_loss:.4f}")

    # save model
    Path(MODEL_OUTPUT).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_OUTPUT)
    processor.save_pretrained(MODEL_OUTPUT)
    print(f"\nModel saved to {MODEL_OUTPUT}")

if __name__ == "__main__":
    train()
    

# Before running, two things:

# **1.** Make sure you're not running out of VRAM — add this at the top of your terminal session:
# ```
# set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
# ```

# **2.** Then run:
# ```
# python train_layoutlm.py