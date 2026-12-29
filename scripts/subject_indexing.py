"""Conduct the formal LLM-based subject assignment experiment."""

import os
import sys
import json
import csv
import time
import hashlib
import urllib.request

from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

# ==================================================
# PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
PACKAGES_DIR = BASE_DIR / "packages"

if PACKAGES_DIR.is_dir():
    sys.path.insert(0, str(PACKAGES_DIR))

from llama_cpp import Llama  # pylint: disable=wrong-import-position

TEXT_DIR = BASE_DIR / "extracted_text"
PROMPT_FILE = BASE_DIR / "prompt.txt"
RESULTS_DIR = BASE_DIR / "results"

# ==================================================
# MODEL CONFIGURATION
# ==================================================

MODEL = "qwen3.5:9b-q6_K"

EXPECTED_DIGEST = (
    "9e3ab8f836dc02e23101c268326a13b4b"
    "23a8c1ef6aa865df5a669af7c2433ed"
)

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

API_URL = os.environ.get(
    "OLLAMA_API_URL",
    "http://localhost:11434"
).rstrip("/")

# ==================================================
# EXPERIMENT CONFIGURATION
# ==================================================

TEMPERATURE = 0.0
SEED = 42
THINKING = False

MAX_CONTEXT = 262144
MAX_OUTPUT_TOKENS = 2048

PROMPT_BUFFER = 512

CONTEXT_SIZES = [
    16384,
    32768,
    65536,
    131072,
    262144
]

# Observed prompt overhead from the original pilot.
PILOT_PROMPT_OVERHEAD = 72

# Diagnostic tolerance for tokenisation differences.
TOKEN_TOLERANCE = 16

REQUEST_TIMEOUT = 3600

SUMMARY_FIELDS = [
    "book_id",
    "book_tokens",
    "context",
    "prompt_tokens",
    "output_tokens",
    "subject_count",
    "duration_seconds",
    "completion_reason",
    "status",
    "error"
]

SUBJECTS_FIELDS = [
    "book_id",
    "subject_position",
    "subject"
]

# ==================================================
# GENERAL HELPER FUNCTIONS
# ==================================================


def utc_now():
    """Return the current UTC time in ISO format."""

    return datetime.now(timezone.utc).isoformat()


def api_request(endpoint, request_payload=None):
    """Send a request to the configured Ollama API."""

    data = (
        json.dumps(request_payload).encode("utf-8")
        if request_payload is not None
        else None
    )

    request = urllib.request.Request(
        API_URL + endpoint,
        data=data,
        headers={
            "Content-Type": "application/json"
        }
    )

    with urllib.request.urlopen(
        request,
        timeout=REQUEST_TIMEOUT
    ) as api_response:

        return json.load(api_response)


def save_json(path, data):
    """Save data as a UTF-8 encoded JSON file."""

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


def sha256_file(path):
    """Calculate a SHA-256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def package_version(package_name):
    """Return an installed package version if available."""

    try:
        return version(package_name)

    except PackageNotFoundError:
        return None


def count_tokens(text, tokenizer):
    """Count tokens using the selected GGUF tokenizer."""

    return len(
        tokenizer.tokenize(
            text.encode("utf-8"),
            add_bos=False,
            special=False
        )
    )


def select_context(text_token_count, prompt_token_count):
    """Select the smallest sufficient context allocation."""

    required = (
        text_token_count
        + prompt_token_count
        + PROMPT_BUFFER
        + MAX_OUTPUT_TOKENS
    )

    for context_size in CONTEXT_SIZES:

        if required <= context_size:
            return context_size

    return None


def unload_model():
    """Request that Ollama unload the model from memory."""

    return api_request(
        "/api/generate",
        {
            "model": MODEL,
            "keep_alive": 0
        }
    )


# ==================================================
# MODEL VERIFICATION
# ==================================================


def verify_model():
    """Verify the availability and identity of the model."""

    ollama_version = api_request("/api/version")
    installed_models = api_request("/api/tags")

    selected_model = next(
        (
            model
            for model in installed_models["models"]
            if model["name"] == MODEL
        ),
        None
    )

    if selected_model is None:
        raise RuntimeError(
            f"Model not available: {MODEL}"
        )

    if selected_model["digest"] != EXPECTED_DIGEST:
        raise RuntimeError(
            "Model digest differs from the original "
            "experimental model.\n"
            f"Expected: {EXPECTED_DIGEST}\n"
            f"Actual: {selected_model['digest']}"
        )

    model_info = api_request(
        "/api/show",
        {"model": MODEL}
    )

    return ollama_version, installed_models, model_info


# ==================================================
# SAMPLE PREPARATION
# ==================================================


def prepare_sample(books, tokenizer, prompt_token_count):
    """Determine document lengths and experimental eligibility."""

    sample = []

    print("\nChecking book eligibility...\n")

    for book_path in books:

        book_text = book_path.read_text(
            encoding="utf-8"
        )

        book_tokens = count_tokens(
            book_text,
            tokenizer
        )

        context = select_context(
            book_tokens,
            prompt_token_count
        )

        record = {
            "book_id": book_path.stem,
            "filename": book_path.name,
            "characters": len(book_text),
            "words": len(book_text.split()),
            "book_tokens": book_tokens,
            "context": context,
            "sha256": sha256_file(book_path),
            "eligible": (
                context is not None
                and bool(book_text.strip())
            ),
            "exclusion_reason": None
        }

        if not book_text.strip():

            record["exclusion_reason"] = "Empty text"

        elif context is None:

            record["exclusion_reason"] = (
                "Complete text exceeds supported "
                "context capacity"
            )

        sample.append(record)

        status = (
            "ELIGIBLE"
            if record["eligible"]
            else "EXCLUDED"
        )

        print(
            f"{book_path.stem}: "
            f"{book_tokens:,} tokens | "
            f"{status}"
        )

    return sample


# ==================================================
# REQUEST PREPARATION
# ==================================================


def build_payload(book_text, system_prompt, context):
    """Build an independent subject assignment request."""

    return {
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
        "think": THINKING,
        "format": "json",
        "keep_alive": 0,
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_ctx": context,
            "num_predict": MAX_OUTPUT_TOKENS
        }
    }


# ==================================================
# INPUT AND OUTPUT VALIDATION
# ==================================================


def validate_input(book, response, record):
    """Check for indications of possible input truncation."""

    actual_prompt_tokens = response.get(
        "prompt_eval_count"
    )

    expected_prompt_tokens = (
        book["book_tokens"]
        + PILOT_PROMPT_OVERHEAD
    )

    record["input_validation"] = {
        "expected_prompt_tokens": expected_prompt_tokens,
        "actual_prompt_tokens": actual_prompt_tokens,
        "tolerance": TOKEN_TOLERANCE
    }

    if actual_prompt_tokens is None:

        raise ValueError(
            "Missing prompt token count."
        )

    if actual_prompt_tokens < (
        expected_prompt_tokens - TOKEN_TOLERANCE
    ):

        raise ValueError(
            "Possible input truncation: "
            f"expected approximately "
            f"{expected_prompt_tokens:,} "
            f"prompt tokens, received "
            f"{actual_prompt_tokens:,}."
        )

    if actual_prompt_tokens > (
        book["context"] - MAX_OUTPUT_TOKENS
    ):

        raise ValueError(
            "Insufficient reserved output capacity."
        )


def validate_output(response):
    """Validate the completion status and JSON subject list."""

    if response.get("done") is not True:

        raise ValueError(
            "Inference did not complete."
        )

    completion_reason = response.get("done_reason")

    if completion_reason != "stop":

        raise ValueError(
            f"Unexpected completion reason: "
            f"{completion_reason}"
        )

    content = response["message"]["content"]

    parsed = json.loads(content)

    if not isinstance(parsed, dict):

        raise ValueError(
            "Response is not a JSON object."
        )

    if set(parsed.keys()) != {"subjects"}:

        raise ValueError(
            "Unexpected JSON structure."
        )

    subjects = parsed["subjects"]

    if not isinstance(subjects, list):

        raise ValueError(
            "Subjects must be a list."
        )

    if not all(
        isinstance(subject, str)
        and subject.strip()
        for subject in subjects
    ):

        raise ValueError(
            "Invalid subject term."
        )

    return subjects


# ==================================================
# INDIVIDUAL BOOK PROCESSING
# ==================================================


def process_book(
    book,
    system_prompt,
    raw_dir,
    subjects_writer,
    subjects_file,
    summary_writer,
    summary_file
):
    """Process one book and preserve its experimental records."""

    book_id = book["book_id"]
    context = book["context"]

    book_path = TEXT_DIR / book["filename"]
    raw_path = raw_dir / f"{book_id}.json"

    record = {
        "book": book,
        "started_at_utc": utc_now(),
        "request": None,
        "response": None,
        "subjects": None,
        "status": "started",
        "error": None
    }

    summary = {
        "book_id": book_id,
        "book_tokens": book["book_tokens"],
        "context": context
    }

    start = time.perf_counter()

    try:

        # Verify that the input has not changed.

        if sha256_file(book_path) != book["sha256"]:

            raise RuntimeError(
                "Book text changed after "
                "eligibility assessment."
            )

        book_text = book_path.read_text(
            encoding="utf-8"
        )

        payload = build_payload(
            book_text,
            system_prompt,
            context
        )

        record["request"] = payload

        # Preserve the request before inference.

        save_json(raw_path, record)

        print(
            "Waiting for Qwen...",
            flush=True
        )

        response = api_request(
            "/api/chat",
            payload
        )

        elapsed = time.perf_counter() - start

        record["response"] = response
        record["duration_seconds"] = elapsed

        actual_prompt_tokens = response.get(
            "prompt_eval_count"
        )

        output_tokens = response.get(
            "eval_count"
        )

        completion_reason = response.get(
            "done_reason"
        )

        summary.update({
            "prompt_tokens": actual_prompt_tokens,
            "output_tokens": output_tokens,
            "duration_seconds": round(elapsed, 2),
            "completion_reason": completion_reason
        })

        # Preserve the original response before validation.

        save_json(raw_path, record)

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

        validate_input(
            book,
            response,
            record
        )

        subjects = validate_output(response)

        # Preserve subjects exactly as generated.

        record["subjects"] = subjects
        record["status"] = "success"

        summary["subject_count"] = len(subjects)
        summary["status"] = "success"

        print("\nGenerated subjects:")

        for position, subject in enumerate(
            subjects,
            start=1
        ):

            print(f"  {position}. {subject}")

            subjects_writer.writerow({
                "book_id": book_id,
                "subject_position": position,
                "subject": subject
            })

        subjects_file.flush()

        print(f"\nDuration: {elapsed:.2f} seconds")

        print(
            f"Prompt tokens: "
            f"{actual_prompt_tokens:,}"
        )

        print("Status: SUCCESS")

    except KeyboardInterrupt:

        record["status"] = "interrupted"
        record["error"] = "Interrupted by user"

        summary["status"] = "interrupted"
        summary["error"] = "Interrupted by user"

        raise

    except Exception as error:  # pylint: disable=broad-exception-caught

        record["status"] = "error"
        record["error"] = str(error)

        summary["status"] = "error"
        summary["error"] = str(error)

        print(f"\nERROR: {error}")

    finally:

        if "duration_seconds" not in record:

            record["duration_seconds"] = (
                time.perf_counter() - start
            )

        summary["duration_seconds"] = round(
            record["duration_seconds"],
            2
        )

        record["finished_at_utc"] = utc_now()

        save_json(raw_path, record)

        summary_writer.writerow(summary)
        summary_file.flush()

        # Release model resources between documents.

        try:
            unload_model()

        except Exception as error:  # pylint: disable=broad-exception-caught

            print(
                f"Model unload warning: {error}"
            )


# ==================================================
# EXPERIMENT EXECUTION
# ==================================================


def run_experiment(
    sample,
    system_prompt,
    experiment_dir
):
    """Run the formal experiment for all eligible documents."""

    raw_dir = experiment_dir / "raw"
    raw_dir.mkdir()

    subjects_path = experiment_dir / "subjects.csv"
    summary_path = experiment_dir / "summary.csv"

    eligible_books = sorted(
        [
            book
            for book in sample
            if book["eligible"]
        ],
        key=lambda book: book["book_tokens"]
    )

    print(
        f"\nEligible books: "
        f"{len(eligible_books)}/{len(sample)}"
    )

    experiment_start = time.perf_counter()

    with (
        subjects_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as subjects_file,

        summary_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as summary_file
    ):

        subjects_writer = csv.DictWriter(
            subjects_file,
            fieldnames=SUBJECTS_FIELDS
        )

        summary_writer = csv.DictWriter(
            summary_file,
            fieldnames=SUMMARY_FIELDS
        )

        subjects_writer.writeheader()
        summary_writer.writeheader()

        # Record excluded documents.

        for book in sample:

            if not book["eligible"]:

                summary_writer.writerow({
                    "book_id": book["book_id"],
                    "book_tokens": book["book_tokens"],
                    "status": "excluded",
                    "error": book["exclusion_reason"]
                })

        summary_file.flush()

        # Process eligible documents independently.

        for index, book in enumerate(
            eligible_books,
            start=1
        ):

            print("\n" + "=" * 60)

            print(
                f"Book {index}/{len(eligible_books)}: "
                f"{book['book_id']}"
            )

            print(
                f"Book tokens: "
                f"{book['book_tokens']:,}"
            )

            print(
                f"Context: "
                f"{book['context']:,}"
            )

            process_book(
                book,
                system_prompt,
                raw_dir,
                subjects_writer,
                subjects_file,
                summary_writer,
                summary_file
            )

    total_duration = (
        time.perf_counter() - experiment_start
    )

    with summary_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as summary_file:

        summary_rows = list(
            csv.DictReader(summary_file)
        )

    experiment_summary = {
        "experiment_id": experiment_dir.name,
        "finished_at_utc": utc_now(),
        "total_books": len(sample),
        "eligible_books": len(eligible_books),
        "excluded_books": sum(
            row["status"] == "excluded"
            for row in summary_rows
        ),
        "successful_books": sum(
            row["status"] == "success"
            for row in summary_rows
        ),
        "failed_books": sum(
            row["status"] == "error"
            for row in summary_rows
        ),
        "total_duration_seconds": total_duration
    }

    save_json(
        experiment_dir / "experiment_summary.json",
        experiment_summary
    )

    return experiment_summary


# ==================================================
# MAIN
# ==================================================


def main():
    """Initialise, document and execute the formal experiment."""

    print("=" * 60)
    print("QWEN SUBJECT ASSIGNMENT EXPERIMENT")
    print("=" * 60)

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"GGUF model not found: {MODEL_PATH}\n"
            "Set QWEN_MODEL_PATH to the location "
            "of your GGUF model file."
        )

    if not PROMPT_FILE.is_file():

        raise FileNotFoundError(
            f"Prompt not found: {PROMPT_FILE}"
        )

    books = sorted(TEXT_DIR.glob("*.txt"))

    if not books:

        raise FileNotFoundError(
            f"No book texts found in {TEXT_DIR}"
        )

    system_prompt = PROMPT_FILE.read_text(
        encoding="utf-8"
    )

    print(f"Model: {MODEL}")
    print(f"Model path: {MODEL_PATH}")
    print(f"Ollama API: {API_URL}")

    (
        ollama_version,
        installed_models,
        model_info
    ) = verify_model()

    # ----------------------------------------------
    # INITIALISE TOKENIZER
    # ----------------------------------------------

    print("Loading tokenizer...")

    tokenizer = Llama(
        model_path=str(MODEL_PATH),
        vocab_only=True,
        verbose=False
    )

    try:

        prompt_tokens = count_tokens(
            system_prompt,
            tokenizer
        )

        sample = prepare_sample(
            books,
            tokenizer,
            prompt_tokens
        )

    finally:

        tokenizer.close()

    # ----------------------------------------------
    # CREATE EXPERIMENT DIRECTORY
    # ----------------------------------------------

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    experiment_dir = RESULTS_DIR / timestamp

    experiment_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # ----------------------------------------------
    # SAVE EXPERIMENT CONFIGURATION
    # ----------------------------------------------

    experiment_config = {
        "experiment_id": timestamp,
        "started_at_utc": utc_now(),
        "model": MODEL,
        "model_digest": EXPECTED_DIGEST,
        "ollama_version": ollama_version,
        "api_url": API_URL,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "thinking": THINKING,
        "max_context": MAX_CONTEXT,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "context_sizes": CONTEXT_SIZES,
        "prompt_buffer": PROMPT_BUFFER,
        "pilot_prompt_overhead": PILOT_PROMPT_OVERHEAD,
        "token_tolerance": TOKEN_TOLERANCE,
        "runs_per_book": 1,
        "input_type": "complete extracted book text",
        "bibliographic_metadata": False,
        "controlled_vocabulary": False,
        "output_language": "Estonian",
        "output_format": "json",
        "system_prompt": system_prompt,
        "system_prompt_tokens": prompt_tokens,
        "prompt_sha256": sha256_file(PROMPT_FILE),
        "script_sha256": sha256_file(Path(__file__)),
        "python_version": sys.version,
        "dependencies": {
            "pymupdf": package_version("pymupdf"),
            "llama-cpp-python": package_version(
                "llama-cpp-python"
            )
        },
        "model_path": str(MODEL_PATH),
        "tokenizer_model_sha256": sha256_file(
            MODEL_PATH
        )
    }

    save_json(
        experiment_dir / "experiment_config.json",
        experiment_config
    )

    save_json(
        experiment_dir / "model_info.json",
        model_info
    )

    save_json(
        experiment_dir / "installed_models.json",
        installed_models
    )

    save_json(
        experiment_dir / "sample.json",
        sample
    )

    (experiment_dir / "prompt.txt").write_text(
        system_prompt,
        encoding="utf-8"
    )

    # ----------------------------------------------
    # RUN FORMAL EXPERIMENT
    # ----------------------------------------------

    experiment_summary = run_experiment(
        sample,
        system_prompt,
        experiment_dir
    )

    # ----------------------------------------------
    # DISPLAY FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPLETE")
    print("=" * 60)

    print(
        f"Successful books: "
        f"{experiment_summary['successful_books']}"
    )

    print(
        f"Excluded books: "
        f"{experiment_summary['excluded_books']}"
    )

    print(
        f"Failed books: "
        f"{experiment_summary['failed_books']}"
    )

    print(
        f"Total duration: "
        f"{experiment_summary['total_duration_seconds'] / 60:.2f} "
        "minutes"
    )

    print(
        f"\nResults saved to:\n"
        f"{experiment_dir}"
    )


if __name__ == "__main__":
    main()
