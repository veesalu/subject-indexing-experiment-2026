"""Extract textual content from PDF files for subject indexing."""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PACKAGES_DIR = BASE_DIR / "packages"

if PACKAGES_DIR.is_dir():
    sys.path.insert(0, str(PACKAGES_DIR))

import pymupdf  # pylint: disable=wrong-import-position

BOOKS_DIR = BASE_DIR / "input"
TEXT_DIR = BASE_DIR / "extracted_text"


def main():
    """Extract and save the textual content of each PDF."""

    BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(BOOKS_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {BOOKS_DIR}")
        return

    for pdf_path in pdf_files:

        with pymupdf.open(pdf_path) as document:
            pages = [
                page.get_text()
                for page in document
            ]

        text = "\n\n".join(pages)

        output_path = TEXT_DIR / f"{pdf_path.stem}.txt"

        output_path.write_text(
            text,
            encoding="utf-8"
        )

        empty_pages = sum(
            not page.strip()
            for page in pages
        )

        print(f"Work: {pdf_path.name}")
        print(f"Pages: {len(pages)}")
        print(f"Characters: {len(text):,}")
        print(f"Pages without text: {empty_pages}")
        print(f"Saved to: {output_path}")
        print()


if __name__ == "__main__":
    main()
