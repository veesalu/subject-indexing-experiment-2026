"""Run an independent Qwen subject assignment pilot."""

import json
import urllib.request
import urllib.error
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone

# -------------------------------
# CONFIGURATION
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL = "qwen3.5:9b-q6_K"
API_URL = "http://localhost:11434/api/chat"

MAX_CONTEXT = 262144
MAX_OUTPUT_TOKENS = 2048

PROMPT = BASE_DIR / "prompt.txt"
PILOTS_DIR = BASE_DIR / "pilots"

PILOTS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------
# COMMAND-LINE ARGUMENTS
# -------------------------------

parser = argparse.ArgumentParser(
    description="Run a Qwen subject assignment pilot."
)

parser.add_argument(
    "book_id",
    help="Book identifier, without the .txt extension"
)

parser.add_argument(
    "context",
    type=int,
    help="Context window size in tokens"
)

args = parser.parse_args()

if not MAX_OUTPUT_TOKENS < args.context <= MAX_CONTEXT:
    parser.error(
        f"Context must be greater than {MAX_OUTPUT_TOKENS} "
        f"and no greater than {MAX_CONTEXT}."
    )

# -------------------------------
# LOAD BOOK AND PROMPT
# -------------------------------

BOOK = (
    BASE_DIR
    / "extracted_text"
    / f"{args.book_id}.txt"
)

if not BOOK.is_file():
    raise FileNotFoundError(f"Book not found: {BOOK}")

if not PROMPT.is_file():
    raise FileNotFoundError(f"Prompt not found: {PROMPT}")

book_text = BOOK.read_text(encoding="utf-8")
system_prompt = PROMPT.read_text(encoding="utf-8")

# -------------------------------
# PREPARE REQUEST
# -------------------------------

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "system",
            "content": system_prompt
        },
        {
            "role": "user",
            "content": book_text
        }
    ],
    "stream": False,
    "think": False,
    "format": "json",
    "options": {
        "temperature": 0.0,
        "seed": 42,
        "num_ctx": args.context,
        "num_predict": MAX_OUTPUT_TOKENS
    }
}

request = urllib.request.Request(
    API_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"}
)

# -------------------------------
# RUN PILOT
# -------------------------------

print(f"Processing: {BOOK.name}")
print(f"Characters: {len(book_text):,}")
print(f"Context window: {args.context:,}")
print(f"Model: {MODEL}")
print("Waiting for Qwen...", flush=True)

start = time.perf_counter()

try:
    with urllib.request.urlopen(
        request, timeout=3600
    ) as response:
        result = json.load(response)

except urllib.error.HTTPError as error:
    error_body = error.read().decode(
        "utf-8", errors="replace"
    )

    print("\nOLLAMA API ERROR")
    print(f"HTTP status: {error.code}")
    print(f"Reason: {error.reason}")
    print(f"Model: {MODEL}")
    print(f"Context: {args.context:,}")
    print(f"Server response: {error_body}")

    raise SystemExit(1) from error

except urllib.error.URLError as error:
    print("\nCONNECTION ERROR")
    print(f"API URL: {API_URL}")
    print(f"Reason: {error.reason}")

    raise SystemExit(1) from error

elapsed = time.perf_counter() - start

# -------------------------------
# DISPLAY RESULTS
# -------------------------------

print("\nGenerated subjects:")
print(result["message"]["content"])

print("\nTechnical information:")
print("Prompt tokens:", result.get("prompt_eval_count"))
print("Output tokens:", result.get("eval_count"))
print("Completion reason:", result.get("done_reason"))
print("Duration:", round(elapsed, 2), "seconds")

if result.get("done_reason") == "length":
    print("\nWARNING: Output token limit reached.")

# -------------------------------
# SAVE PILOT RESULTS
# -------------------------------

timestamp = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

output = {
    "timestamp_utc": timestamp,
    "book": BOOK.name,
    "characters": len(book_text),
    "context_length": args.context,
    "request": payload,
    "response": result,
    "duration_seconds": elapsed
}

output_path = (
    PILOTS_DIR
    / f"{args.book_id}_ctx{args.context}_{timestamp}.json"
)

output_path.write_text(
    json.dumps(output, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"\nSaved to: {output_path}")
