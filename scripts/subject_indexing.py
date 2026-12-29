"""Report character and word counts of extracted book texts."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "extracted_text"


def main():
    """Inspect the lengths of extracted textual documents."""

    text_files = sorted(TEXT_DIR.glob("*.txt"))

    if not text_files:
        print(f"No text files found in {TEXT_DIR}")
        return

    print(
        f"{'Work':<30} "
        f"{'Characters':>12} "
        f"{'Words':>12}"
    )

    print("-" * 58)

    for path in text_files:

        text = path.read_text(encoding="utf-8")

        characters = len(text)
        words = len(text.split())

        print(
            f"{path.name:<30} "
            f"{characters:>12,} "
            f"{words:>12,}"
        )


if __name__ == "__main__":
    main()
