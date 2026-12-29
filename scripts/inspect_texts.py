"""Report character and word counts of extracted book texts."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TEXT_DIR = BASE_DIR / "extracted_text"

print(f"{'Book':<30} {'Characters':>12} {'Words':>12}")
print("-" * 58)

for path in sorted(TEXT_DIR.glob("*.txt")):
    text = path.read_text(encoding="utf-8")

    characters = len(text)
    words = len(text.split())

    print(f"{path.name:<30} {characters:>12,} {words:>12,}")
