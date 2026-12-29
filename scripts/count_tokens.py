"""Count document tokens using the tokenizer of a GGUF model."""

import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PACKAGES_DIR = BASE_DIR / "packages"

if PACKAGES_DIR.is_dir():
    sys.path.insert(0, str(PACKAGES_DIR))

from llama_cpp import Llama  # pylint: disable=wrong-import-position

TEXT_DIR = BASE_DIR / "extracted_text"

MODEL_PATH = Path(
    os.environ.get(
        "QWEN_MODEL_PATH",
        str(
            BASE_DIR
            / "models"
            / "Qwen3.5-9B-Q6_K.gguf"
        )
    )
).expanduser().resolve()


def main():
    """Calculate model-specific token counts for all book texts."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"GGUF model not found: {MODEL_PATH}\n"
            "Set QWEN_MODEL_PATH to the location "
            "of your GGUF model file."
        )

    text_files = sorted(TEXT_DIR.glob("*.txt"))

    if not text_files:
        print(f"No text files found in {TEXT_DIR}")
        return

    tokenizer = Llama(
        model_path=str(MODEL_PATH),
        vocab_only=True,
        verbose=False
    )

    try:

        print(f"{'Book':<25} {'Tokens':>12}")
        print("-" * 39)

        for path in text_files:

            text = path.read_text(encoding="utf-8")

            tokens = tokenizer.tokenize(
                text.encode("utf-8"),
                add_bos=False,
                special=False
            )

            print(
                f"{path.name:<25} "
                f"{len(tokens):>12,}"
            )

    finally:
        tokenizer.close()


if __name__ == "__main__":
    main()
