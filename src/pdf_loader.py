import fitz
import os


def load_pdf(file_path: str) -> list[dict]:

    # make sure the file actually exists before trying to open it
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find PDF at: {file_path}")

    doc   = fitz.open(file_path)
    pages = []

    for page_num, page in enumerate(doc):
        text = page.get_text().strip()

        # skip pages that are mostly images or completely blank
        # these add noise to the index without any useful content
        if len(text) < 50:
            continue

        pages.append({
            "page": page_num + 1,  # humans count pages from 1, not 0
            "text": text
        })

    doc.close()

    print(f"Loaded {len(pages)} pages from: {os.path.basename(file_path)}")
    return pages