# postprocess.py
# Goal: convert flat model predictions → structured row dicts ready for SQL
# Run: python postprocess.py

import json
import re
from pathlib import Path
from datetime import datetime
from test_layoutlm import predict_page

# ── CONFIG ────────────────────────────────────────────────────────────────────
MODEL_PATH    = "data/model"
PARSER_JSON   = "parsers/report-canadavie.parser.json"
PAGES_FOLDER  = "pages/canadavie"
OUTPUT_FILE   = "data/output/structured_rows.json"
Y_TOLERANCE   = 5.0   # points — tokens within this y-range are on the same row

# page-level fields — appear once per page, not per row
PAGE_FIELDS = {
    "ADVISOR_NAME", "ADVISOR_CODE",
    "FIRM_NAME", "FIRM_CODE",
    "INSURER_NAME",
    "REPORT_DATE", "REPORT_DATE_START", "REPORT_DATE_END",
}
# ─────────────────────────────────────────────────────────────────────────────

# ── VALUE PARSERS ─────────────────────────────────────────────────────────────

def parse_money(s):
    """'1 234,56 $' or '1,234.56' → 1234.56 or None"""
    if not s:
        return None
    s = s.replace(" ", "").replace("$", "").replace("\xa0", "").strip()
    # detect French format: comma as decimal separator
    if re.search(r",\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None

def parse_rate(s):
    """'5,00' or '5.00%' or '100,00' → 0.05 or None"""
    if not s:
        return None
    s = s.replace("%", "").replace(" ", "").strip()
    if re.search(r",\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        val = float(s)
        # if value > 1 assume it's a percentage (e.g. 5.0 → 0.05)
        return val / 100.0 if val > 1.0 else val
    except ValueError:
        return None

def parse_date(s):
    """Try multiple date formats → 'YYYY-MM-DD' or None"""
    if not s:
        return None
    s = s.strip()
    formats = [
        "%d-%b-%Y",   # 02-Jan-2026
        "%Y-%m-%d",   # 2026-01-02
        "%d/%m/%Y",   # 02/01/2026  ← DD/MM/YYYY only, no MM/DD
        "%d-%m-%Y",   # 02-01-2026
    ]
    # normalize French month abbreviations
    fr_months = {
        "janv": "jan", "févr": "feb", "mars": "mar", "avr": "apr",
        "mai": "may", "juin": "jun", "juil": "jul", "août": "aug",
        "sept": "sep", "oct": "oct", "nov": "nov", "déc": "dec",
        "jan": "jan", "fév": "feb", "jui": "jul",
    }
    # strip time component if present
    s_lower = s.lower()
    s_lower = s_lower.split(" ")[0].split("t")[0]
    for fr, en in fr_months.items():
        s_lower = s_lower.replace(fr, en)
    s_lower = s_lower.replace(".", "")

    for fmt in formats:
        try:
            return datetime.strptime(s_lower, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None

# field type mapping
MONEY_FIELDS = {
    "PREMIUM_AMOUNT", "COMMISSION_RECEIVED", "BALANCE_DUE",
    "CHARGEBACK_AMOUNT", "TRAILER_COMMISSION", "BONUS_AMOUNT",
    "PAYMENT_AMOUNT",
}
RATE_FIELDS = {
    "COMMISSION_RATE", "SHARE_RATE", "CHARGEBACK_RATE",
    "TRAILER_RATE", "FIRST_YEAR_RATE", "RENEWAL_RATE",
}
DATE_FIELDS = {
    "TRANSACTION_DATE", "ISSUE_DATE", "REPORT_DATE",
    "REPORT_DATE_START", "REPORT_DATE_END",
}

def parse_value(field, raw):
    """Parse raw string to typed value based on field type."""
    base = field.replace("B-", "").replace("I-", "")
    if base in MONEY_FIELDS:
        return parse_money(raw)
    if base in RATE_FIELDS:
        return parse_rate(raw)
    if base in DATE_FIELDS:
        return parse_date(raw)
    return raw.strip() if raw else None


# ── GROUPING ──────────────────────────────────────────────────────────────────

def group_by_y(predictions, y_tol=Y_TOLERANCE):
    """Group predictions into horizontal bands by y-center."""
    labeled = [p for p in predictions if not p["label"].startswith("O")]
    if not labeled:
        return [], []

    # separate page-level fields from row-level fields
    page_tokens = [p for p in labeled if p["label"].replace("B-","").replace("I-","") in PAGE_FIELDS]
    row_tokens  = [p for p in labeled if p["label"].replace("B-","").replace("I-","") not in PAGE_FIELDS]

    # sort row tokens by y-center
    def yc(p):
        return (p["bbox"][1] + p["bbox"][3]) / 2.0

    row_tokens.sort(key=lambda p: (yc(p), p["bbox"][0]))

    # group into bands
    bands = []
    current_band = []
    last_yc = None

    for tok in row_tokens:
        y = yc(tok)
        if last_yc is None or abs(y - last_yc) <= y_tol:
            current_band.append(tok)
            last_yc = y if last_yc is None else last_yc
        else:
            if current_band:
                bands.append(current_band)
            current_band = [tok]
            last_yc = y

    if current_band:
        bands.append(current_band)

    return bands, page_tokens


def build_page_context(page_tokens):
    """Build page-level fields dict from page tokens."""
    ctx = {}
    firm_names = []
    for tok in page_tokens:
        base = tok["label"].replace("B-", "").replace("I-", "").lower()
        text = tok["word"].strip()
        if base == "firm_name":
            if tok["label"].startswith("B-"):
                firm_names.append(text)
            else:
                if firm_names:
                    firm_names[-1] = firm_names[-1] + " " + text
        else:
            if base not in ctx:
                ctx[base] = text
            elif tok["label"].startswith("I-"):
                ctx[base] = ctx[base] + " " + text

    if firm_names:
        ctx["firm_name"] = " / ".join(firm_names)

    # parse dates in page context
    for key in ["report_date", "report_date_start", "report_date_end"]:
        if key in ctx:
            ctx[key] = parse_date(ctx[key]) or ctx[key]

    return ctx


def band_to_row(band):
    """Convert one y-band of tokens into a row dict."""
    row = {}
    for tok in band:
        base = tok["label"].replace("B-", "").replace("I-", "").lower()
        text = tok["word"].strip()
        if base in row:
            # append multi-token values (I- continuations)
            row[base] = row[base] + " " + text
        else:
            row[base] = text

    # parse all values
    for key, val in row.items():
        row[key] = parse_value(key.upper(), val)

    return row


# ── MAIN ──────────────────────────────────────────────────────────────────────

def process_page(parser_json, pages_folder, page_number):
    """Run model + post-process one page → list of structured row dicts."""
    predictions = predict_page(
        parser_json  = parser_json,
        pages_folder = pages_folder,
        page_number  = page_number,
    )

    bands, page_tokens = group_by_y(predictions)
    page_ctx = build_page_context(page_tokens)

    rows = []
    for band in bands:
        row = band_to_row(band)
        if not row:
            continue
        # merge page-level context into every row
        row.update({k: v for k, v in page_ctx.items() if k not in row})
        row["page"] = page_number
        rows.append(row)

    return rows


def main():
    rows = process_page(PARSER_JSON, PAGES_FOLDER, PAGE_NUMBER)

    Path(OUTPUT_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_FILE).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone — {len(rows)} rows extracted from page {PAGE_NUMBER}")
    print(f"Saved to {OUTPUT_FILE}\n")

    for i, row in enumerate(rows):
        print(f"Row {i+1}: {json.dumps(row, ensure_ascii=False)}")


PAGE_NUMBER = 45

if __name__ == "__main__":
    main()