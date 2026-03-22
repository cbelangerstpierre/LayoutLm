import fitz
import os

INSURERS = ["canadavie", "empirevie", "manuvie", "rbc"]

PDF_PATH = "reports/report"  # change to your actual pdf filename
OUTPUT_FOLDER = "pages"

for insurer in INSURERS:
    # Create output folder if it doesn't exist  
    os.makedirs(OUTPUT_FOLDER + "/" + insurer, exist_ok=True)

    doc = fitz.open(PDF_PATH + "-" + insurer + ".pdf")

    for page_num in range(len(doc)):
        page = doc[page_num]
        mat = fitz.Matrix(2, 2)  # 2x zoom for good quality
        pix = page.get_pixmap(matrix=mat)
        output_path = os.path.join(OUTPUT_FOLDER, insurer, f"page_{page_num + 1}.png")
        pix.save(output_path)
        print(f"Saved page {page_num + 1} → {output_path}")

    print(f"Done — {len(doc)} pages exported to '{OUTPUT_FOLDER}/{insurer}' folder")