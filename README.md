# LLM-Based Subject Assignment for Digital Heritage

## Overview

This repository contains research scripts for generating subject terms from digital material using a locally deployed large language model (LLM). The scripts were developed as part of a case study investigating algorithmically generated subject terms as a practice of digital heritage mediation.

The repository supports PDF text extraction, document length inspection, model-specific token counting, zero-shot subject assignment, technical validation and experimental data collection.

The generated subject terms are intended for subsequent comparison with subjects assigned by professional cataloguers and a task-specific automatic subject indexing tool trained on bibliographic data. The comparative analysis itself is conducted separately and is not implemented in this repository.

## Research Context

The case study investigates whether a general-purpose LLM reproduces established bibliographic representations or constructs alternative semantic and thematic representations of digital heritage objects. The objective is not to evaluate subject indexing accuracy, but to investigate differences in knowledge representation, interpretive framing and potential access points to digital heritage.

## Experimental Design

The experiment uses Qwen 3.5 9B as a general-purpose language model in a zero-shot subject assignment setting.
Each eligible book is processed independently using its complete extracted textual content.

The model is not provided with:
- External bibliographic metadata.
- Existing subject terms.
- Controlled vocabularies.
- Professional indexing guidelines.
- Examples of subject assignment.
- Information about the research objectives.

The model has not been additionally trained or fine-tuned for bibliographic subject indexing as part of this research. This does not imply that bibliographic data or indexing conventions were absent from its original training data.

Bibliographic information appearing within the extracted text itself, such as title pages and publication details, is retained.

Generated subject terms are preserved in their original form, without linguistic correction, normalisation, deduplication or mapping to controlled vocabularies.

## Project Structure

The current local project is organised as follows:

```text
subject_indexing_experiment/
├── extracted_text/
├── input/
├── pilots/
├── results/
├── scripts/
│   ├── pdftotext.py
│   ├── inspect_texts.py
│   ├── count_tokens.py
│   ├── test_qwen.py
│   └── subject_indexing.py
├── prompt.txt
├── requirements.txt
└── requirements-lock.txt
```

| Directory or file | Description |
| --- | --- |
| `extracted_text/` | UTF-8 encoded texts extracted from PDF files |
| `input/` | Original PDF files used as experimental input |
| `pilots/` | Technical pilot experiment outputs |
| `results/` | Formal experiment outputs |
| `scripts/` | Python scripts for data preparation and experimentation |
| `prompt.txt` | Experimental system prompt |
| `requirements.txt` | Direct Python dependencies with pinned versions |
| `requirements-lock.txt` | Snapshot of the original Python package environment |

Python dependencies and GGUF model files are stored separately from the project in the original development environment.

The `requirements-lock.txt` file documents the original shared Python environment, including packages not directly required by the experimental scripts. It is an environment snapshot rather than a guaranteed cross-platform dependency lockfile.

## Scripts

| Script | Function |
| --- | --- |
| `pdftotext.py` | Extracts textual content from PDF files |
| `inspect_texts.py` | Reports character and word counts |
| `count_tokens.py` | Calculates model-specific token counts |
| `test_qwen.py` | Runs individual technical pilot experiments |
| `subject_indexing.py` | Runs the formal subject assignment experiment and records results |

## Requirements

### Software

The original development environment uses:

| Software | Version |
| --- | --- |
| Python | 3.14.8 |
| Ollama | 0.40.26 |
| PyMuPDF | 2.3 |
| llama-cpp-python | 0.3.38 |
| Operating system | macOS |
| Inference backend | llama.cpp |

The installed version of llama-cpp-python must support the architecture and tokenizer of the selected GGUF model.

Compatibility with other Python versions, operating systems and hardware configurations has not been independently verified.

### Hardware

The original experimental environment is an Apple computer with 24 GiB of unified memory. Hardware requirements depend on the model architecture, quantisation, context window allocation, document length and inference backend. Processing long documents may require substantial memory resources and may result in increased swap usage. The model's advertised maximum context length does not guarantee that the maximum context can be used efficiently on every computer.

## Installation

Clone or download the repository and navigate to the project root.

### Python Dependencies

The `requirements.txt` file specifies the direct external dependencies used by the scripts:

```text
pymupdf==2.3
llama-cpp-python==0.3.38
```

Install the dependencies using:

```bash
python3 -m pip install -r requirements.txt
```

A virtual environment may be used but is not required.

Alternatively, dependencies can be installed into a custom directory without modifying the global Python environment:

```bash
python3 -m pip install \
    --target /path/to/packages \
    -r requirements.txt
```

Configure Python to recognise the custom dependency directory:

```bash
export PYTHONPATH="/path/to/packages${PYTHONPATH:+:$PYTHONPATH}"
```

The updated scripts also support an optional repository-local `packages/` directory. This directory is not required and is not part of the original local project structure.

### Original Package Environment

The following package versions were recorded in the original development environment:

| Package | Version |
| --- | --- |
| diskcache | 5.6.4 |
| flatbuffers | 26.12.11 |
| Jinja2 | 3.1.6 |
| llama_cpp_python | 0.3.38 |
| MarkupSafe | 3.0.4 |
| networkx | 3.7 |
| numpy | 2.6.0 |
| onnxruntime | 1.32.0 |
| packaging | 26.4 |
| protobuf | 7.37.1 |
| psutil | 7.2.2 |
| pymupdf | 2.3 |
| pymupdf_layout | 2.3 |
| pymupdf4llm | 2.3 |
| PyYAML | 6.0.5 |
| tabulate | 0.10.0 |
| typing_extensions | 4.16.0 |

This list documents the original shared development environment. Not all listed packages are required by the experimental scripts.

The `requirements-lock.txt` file is an environment snapshot rather than a guaranteed cross-platform dependency lockfile.

## Model Configuration

The original experiment uses the following model:

| Property | Value |
| --- | --- |
| Model | Qwen 3.5 9B |
| Ollama model tag | `qwen3.5:9b-q6_K` |
| Parameters | 9 billion |
| Quantisation | Q6_K |
| File format | GGUF |
| Model filename | `Qwen3.5-9B-Q6_K.gguf` |
| Maximum context length | 262,144 tokens |
| Inference backend | llama.cpp |
| Ollama version | 0.40.26 |

The model digest reported by Ollama in the original environment is:

```text
9e3ab8f836dc02e23101c268326a13b4b23a8c1ef6aa865df5a669af7c2433ed
```

The formal experiment script verifies the registered Ollama model against this digest.

Researchers attempting to reproduce the original experiment should use the same model artifact and inference configuration. Using a different model version, quantisation or runtime configuration constitutes a modification of the original experimental conditions.

### GGUF Model Location

The GGUF model file is stored separately from the project and must be obtained independently.

Specify its location using the `QWEN_MODEL_PATH` environment variable:

```bash
export QWEN_MODEL_PATH="/path/to/Qwen3.5-9B-Q6_K.gguf"
```

The GGUF file is used by llama-cpp-python for model-specific token counting.

The corresponding model must also be registered in Ollama under the following model tag:

```text
qwen3.5:9b-q6_K
```

The updated scripts support an optional default model location at `models/Qwen3.5-9B-Q6_K.gguf`. This directory does not need to exist when `QWEN_MODEL_PATH` is configured.

Importing the same GGUF file into another Ollama installation does not necessarily produce an identical Ollama model digest, as the digest may also depend on model configuration and associated artifacts.

The formal experiment script stops if the registered model digest differs from the expected digest.

## Starting Ollama

Start the local Ollama server using the command appropriate for your installation.

For a standard Ollama installation:

```bash
ollama serve
```

The original development environment uses a custom Ollama launcher.

Keep the server running throughout the experiment.

Verify that the server is accessible:

```bash
curl http://localhost:11434/api/version
```

List the available models:

```bash
curl http://localhost:11434/api/tags
```

Ensure that the required model is available before proceeding.

### Configuration Variables

| Environment variable | Purpose |
| --- | --- |
| `PYTHONPATH` | Additional Python dependency directory |
| `QWEN_MODEL_PATH` | Location of the GGUF model file |
| `OLLAMA_API_URL` | Ollama server address |

The default Ollama API address is:

```text
http://localhost:11434
```

If Ollama uses a different address or port, configure it using:

```bash
export OLLAMA_API_URL="http://localhost:11435"
```

The original experiment uses a local API endpoint. Configuring a remote endpoint may result in document texts being transmitted outside the local environment.
 
The scripts use project-relative paths for input documents, extracted texts, prompts and experimental outputs.

The shell commands in this README use macOS/Linux shell syntax.
Windows users may need to adapt them to their shell.

## Experimental Workflow

Run the following commands from the project root.

### Step 1. Prepare Input Documents

Place the PDF files in the `input/` directory.

Create the directory if it does not already exist:

```bash
mkdir -p input
```

Use unique and consistent document identifiers as filenames.

For example:

```text
input/
├── book_001.pdf
├── book_002.pdf
└── book_003.pdf
```

Document identifiers associate generated subjects with their source documents. Filenames are not included in the model prompt.

### Step 2. Extract Text

```bash
python3 scripts/pdftotext.py
```

This script extracts textual content from PDF files using PyMuPDF and saves each document as a UTF-8 encoded TXT file in `extracted_text/`.

The extraction procedure does not perform:
- Summarisation.
- Semantic filtering.
- Keyword extraction.
- Bibliographic enrichment.
- Optical character recognition (OCR).

The script reports the document identifier, number of PDF pages, number of extracted characters and number of pages without extracted text.

The extraction procedure relies on the existing PDF text layer. Image-only scanned PDFs require a separate OCR process.

Extracted texts should be inspected for completeness, reading order and text recognition errors before experimentation.

### Step 3. Inspect Extracted Texts

```bash
python3 scripts/inspect_texts.py
```

This script reports the character and word counts of each extracted document.

These measurements provide descriptive information about the input collection but are not used as substitutes for model-specific token counts.

### Step 4. Count Tokens

```bash
python3 scripts/count_tokens.py
```

This script uses the tokenizer embedded in the GGUF model file through llama-cpp-python.

The model is loaded in vocabulary-only mode. Model inference is not performed during this stage.

The reported token counts refer to the extracted document text alone and do not include the system prompt, chat template or generated response.

Token counts are used to determine whether the complete extracted document can fit within the model's supported context window.

### Step 5. Conduct a Pilot Experiment (Optional)

```bash
python3 scripts/test_qwen.py book_001 32768
```

The pilot script accepts two command-line arguments:

| Argument | Description |
| --- | --- |
| `book_id` | Document identifier without the `.txt` extension |
| `context` | Requested context window size in tokens |

Pilot experiments can be used to verify communication with Ollama, output formatting, context window allocation, processing duration and the feasibility of processing long documents.

The updated pilot script stores results in the `pilots/` directory.

The files `pilot_result.json` and `pilot_result_32k.json` in the original project root are outputs from earlier pilot runs.

Pilot results are kept separate from the formal research dataset.

### Step 6. Run the Formal Experiment

```bash
python3 scripts/subject_indexing.py
```

The formal experiment script automatically:
1. Verifies the selected model and its digest.
2. Loads the experimental prompt.
3. Calculates document token counts.
4. Determines document eligibility.
5. Allocates a suitable context window for each eligible document.
6. Processes documents independently in ascending order of token count.
7. Records complete requests and original model responses.
8. Performs technical input and output validation.
9. Exports generated subject terms and experimental metadata.

Documents exceeding the supported context capacity are excluded rather than truncated, summarised or divided into chunks.

Failed requests are documented without automatic retries.

The model is unloaded between documents to reduce retained memory allocations.

## Experimental Prompt

The system prompt is stored in `prompt.txt`:

```text
Assign subject terms to this book.

Provide the subject terms in Estonian.

Return only a JSON object in the following format:

{"subjects": ["subject 1", "subject 2", "subject 3"]}
```

The extracted document text is provided as a separate user message.

The prompt intentionally avoids explicit instructions concerning subject specificity, exhaustivity, number of subject terms, hierarchical relationships, controlled vocabularies and professional indexing conventions.

This minimal prompting strategy is intended to reduce researcher-imposed guidance over the model's subject assignment decisions.

The JSON example specifies the expected output structure. It does not contain examples of actual subject terms.

Although no explicit subject count is prescribed, the example structure and wording may influence the generated output.

The prompt should remain unchanged when reproducing the original experiment.

## Inference Parameters

| Parameter | Value |
| --- | --- |
| Temperature | 0.0 |
| Seed | 42 |
| Thinking mode | Disabled |
| Maximum output length | 2,048 tokens |
| Requests per document | 1 |
| Output language | Estonian |
| Output format | JSON |
| Conversation history | None |
| Controlled vocabulary | None |
| Model retention between documents | Disabled |
| Request timeout | 3,600 seconds |

The context window is selected according to document length from the following candidate allocations:

- 16,384 tokens
- 32,768 tokens
- 65,536 tokens
- 131,072 tokens
- 262,144 tokens

The allocation reserves additional space for the system prompt, chat template and generated response.

Temperature and seed settings are fixed to reduce sampling variability. They do not guarantee identical outputs across different hardware, software versions or inference backends.

Inference parameters not explicitly specified in the request may depend on the model configuration and Ollama runtime defaults.

## Document Eligibility

Documents are eligible for the formal experiment if their complete extracted textual content, together with the system prompt, reserved chat formatting capacity and reserved output capacity, fits within one of the supported context allocations.

The script uses the following values:

| Parameter | Value |
| --- | --- |
| Maximum context | 262,144 tokens |
| Maximum output | 2,048 tokens |
| Additional prompt buffer | 512 tokens |

The required context capacity is calculated as:

```text
Required context =
    document tokens
    + system prompt tokens
    + additional prompt buffer
    + maximum output tokens
```

The smallest candidate context allocation satisfying this requirement is selected.

Documents exceeding the supported context capacity are excluded before subject generation. Empty documents are also excluded.

Exclusion decisions and their reasons are recorded in the experimental output.

This approach avoids introducing additional methodological decisions concerning document segmentation, summarisation or aggregation of subjects generated from separate text segments.

## Experimental Outputs

Each formal experiment creates a separate timestamped directory
within `results/`.

The script is designed to generate the following output structure:

```text
results/
└── experiment_timestamp/
    ├── experiment_config.json
    ├── experiment_summary.json
    ├── model_info.json
    ├── installed_models.json
    ├── sample.json
    ├── prompt.txt
    ├── subjects.csv
    ├── summary.csv
    └── raw/
        └── book_id.json
```

| File | Description |
| --- | --- |
| `experiment_config.json` | Experimental configuration and reproducibility metadata |
| `experiment_summary.json` | Overall experiment statistics |
| `model_info.json` | Model information reported by Ollama |
| `installed_models.json` | Installed model metadata and digests |
| `sample.json` | Document eligibility, token counts and checksums |
| `prompt.txt` | Exact system prompt used in the experiment |
| `subjects.csv` | Generated subject terms in long format |
| `summary.csv` | Technical results and processing status for each document |
| `raw/*.json` | Complete requests, original responses and validation results |

### Subject Dataset

The primary subject dataset is stored in `subjects.csv`.

Each row represents one generated subject term.

| Column | Description |
| --- | --- |
| `book_id` | Unique document identifier |
| `subject_position` | Position of the subject in the generated response |
| `subject` | Original generated subject term |

Subject terms are preserved exactly as generated by the model.

No linguistic correction, normalisation, lemmatisation, deduplication or controlled vocabulary mapping is performed.

The resulting dataset can be used for subsequent comparative analysis with subject terms generated through other subject assignment practices.

### Technical Summary

The `summary.csv` file records:

| Column | Description |
| --- | --- |
| `book_id` | Document identifier |
| `book_tokens` | Number of tokens in the extracted text |
| `context` | Allocated context window |
| `prompt_tokens` | Prompt token count reported by Ollama |
| `output_tokens` | Number of generated tokens |
| `subject_count` | Number of generated subject terms |
| `duration_seconds` | Processing duration |
| `completion_reason` | Reported inference completion reason |
| `status` | Processing status |
| `error` | Error or exclusion description |

Possible processing statuses include:

- `success`: the request completed and passed technical validation.
- `excluded`: the document did not meet the eligibility criteria.
- `error`: the request failed or did not pass technical validation.
- `interrupted`: the experiment was interrupted by the user.

### Raw Experimental Records

Individual JSON records contain the complete request submitted to the model, including the extracted document text and system prompt.

They also contain the original model response, technical metadata, processing duration and validation results.

These records support transparency and provide an audit trail for the experimental procedure.

## Input and Output Validation

The experiment includes technical safeguards intended to identify incomplete or invalid responses.

### Input Validation

Input validation compares the independently calculated document token count with the prompt token count reported by Ollama.

The implementation uses a prompt and chat-template overhead of 72 tokens, observed during pilot testing, with a tolerance of 16 tokens.

```text
Expected prompt tokens = document tokens + 72
```

A reported prompt token count below the expected count minus the specified tolerance is treated as an indication of possible input truncation.

This is a diagnostic procedure rather than definitive proof that the entire input has been processed.

Researchers using a different prompt, model or chat template should reassess these values.

### Output Validation

Output validation checks:

- Whether inference completed.
- The reported completion reason.
- Whether sufficient context capacity was reserved.
- Whether the response contains valid JSON.
- Whether the expected subject list is present.
- Whether individual subject terms are non-empty strings.

The original response is preserved even if it fails technical validation.

An empty subject list is permitted by the current validation logic.

Technical validation does not assess the semantic appropriateness, linguistic correctness, output language or bibliographic accuracy of generated subject terms.

These aspects are intended to be examined separately during research analysis.

## Reproducibility

The experimental workflow records:
- Model identifier and digest.
- Ollama version.
- Python version.
- Python dependency versions, where available.
- Experimental prompt.
- Inference parameters.
- Context allocation.
- Document token counts.
- Complete model requests and responses.
- Processing duration.
- Technical validation results.
- Document eligibility and exclusion reasons.
- Experiment timestamps.

SHA-256 checksums are calculated for:

- Extracted input texts.
- Experimental prompt.
- Formal experiment script.
- GGUF tokenizer model file.

To support reproduction of the original experiment, researchers should retain the same input documents, extracted texts, model artifact, model registration configuration, experimental prompt, inference parameters and software versions.

Exact reproduction may also require matching hardware and inference backend configuration.

The scripts are designed to support different local installation structures through configurable paths and project-relative directories.

Independent cross-platform testing has not yet been completed.

## Methodological Limitations

The following limitations should be considered when interpreting the generated subject terms:

- A general-purpose LLM may reproduce bibliographic conventions encountered during its original training.
- The absence of explicit bibliographic guidance does not establish the absence of bibliographic influences.
- PDF text extraction may preserve OCR errors or introduce reading-order problems.
- Visual elements are not included in the text-based input.
- Long-context processing does not guarantee equal consideration of all parts of a document.
- Prompt wording, output language, model quantisation and inference parameters may influence generated subjects.
- The JSON formatting example may influence the structure or number of generated subjects.
- Different context allocations may introduce additional variability.
- Documents exceeding the model's context capacity are excluded, potentially affecting sample composition.
- A single request per document does not establish output stability.
- Differences between human and algorithmic subject assignment may partly reflect differences in available input information.
- Technical validation cannot establish the semantic quality or completeness of the generated representation.

The results should therefore be interpreted as representations generated by a particular model under specified experimental conditions rather than as generalisable characteristics of all large language models.

## Data Availability and Responsible Use

This repository provides the source code, experimental prompt and dependency specifications required to reproduce the experimental workflow.

The original PDF files, extracted texts, pilot experiment results and formal experimental outputs are not included in the public repository due to potential copyright and access restrictions associated with the source materials. Raw experimental records contain the complete textual content submitted to the model and are therefore not publicly distributed.

Researchers wishing to reproduce the experimental workflow must provide their own legally accessible source documents and ensure compliance with applicable copyright, licensing and data management requirements.

The experiment is designed to run locally without transmitting document texts to an external LLM service.

The availability of the source code supports methodological transparency and reproducibility of the experimental procedure, rather than direct replication of the original research dataset.

### Technical Documentation

- [Ollama](https://docs.ollama.com/)
- [Ollama Chat API](https://docs.ollama.com/api/chat)
- [Ollama Context Length](https://docs.ollama.com/context-length)
- [Ollama Structured Outputs](https://docs.ollama.com/capabilities/structured-outputs)
- [PyMuPDF](https://pymupdf.readthedocs.io/en/latest/)
- [llama-cpp-python](https://llama-cpp-python.readthedocs.io/en/latest/)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [Qwen](https://github.com/QwenLM)

## AI Assistance Disclosure

OpenAI's GPT-6.2 was used as an AI-assisted development tool during the preparation of this repository.

Its contributions included troubleshooting and refactoring Python scripts, improving code portability, assisting with technical documentation, and drafting this README file. The research objectives, methodological decisions, experimental design and interpretation of the research results remain the responsibility of the researcher. ChatGPT is not used as the subject assignment model in the experimental workflow.

The subject terms collected through the experimental scripts are generated using the locally deployed Qwen model under the documented experimental conditions.

## Author

**Greete Veesalu**

Developed as part of academic research into algorithmically generated subject terms and the mediation of digital heritage.

## Licence

The source code is intended to be distributed under the MIT License.

This licence does not extend to third-party model weights, digitised
source documents, extracted texts or research datasets, which
remain subject to their respective licences and rights restrictions.

Copyright (c) 2026 Greete Veesalu.
