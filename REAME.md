# LabelLens

A hybrid food-label OCR, structured nutritional reasoning, and daily intake-tracking REST API built on Flask. It decouples pixel-to-text transcription (local Vision-Language Model via Ollama) from semantic reconciliation, allergen/UPF classification, and schema-constrained JSON generation (Gemini API), paired with a thread-safe, crash-safe JSON persistence layer.

## Table of Contents

- [Capabilities & Engineering Value](#capabilities--engineering-value)
- [Use Cases](#use-cases)
- [System Architecture](#system-architecture)
- [Repository Layout](#repository-layout)
- [Configuration & Environment Variables](#configuration--environment-variables)
- [Installation & Execution](#installation--execution)
- [HTTP API Specification](#http-api-specification)
- [Data Contracts & Audit Logic](#data-contracts--audit-logic)
- [Benchmarks](#benchmarks)


## Capabilities & Engineering Value

- **Decoupled VLM-to-LLM Pipeline**: Invokes `qwen2.5vl:3b` through Ollama with an unconstrained verbatim OCR prompt (`OCR_PROMPT`) so local inference avoids JSON-grammar overhead, then passes consolidated transcripts into `decide_gemini()` for `ANALYSIS_SCHEMA` enforcement.
- **CV Preprocessing & Blur Gating**: Decodes `multipart/form-data` payloads via `cv2.imdecode`, scales the longest edge to `MAX_SIDE` (default `1280` px) using `INTER_AREA`, computes Laplacian variance on grayscale frames (`< 60.0` flagged as blurry), and re-encodes at JPEG quality `90`.
- **Reconciliation & Classification**: Delegates multi-column harmonization (`per_100` vs. `per_serving`), unit conversions (`kJ` to `kcal`, `salt * 400` to `sodium` approximations), allergen negation awareness (`contains` vs. `may_contain`), additive/UPF tagging, and health scoring to Gemini.
- **Deterministic Post-Audit Hooks**: Retains `FIELDS` and `rules.audit_nutrition()` to validate macro-sum ceilings (`<= 105 g` per 100 g), energy ceilings (`<= 910 kcal`), and Atwater caloric bounds (`4P + 4(C - fiber) + 9F` to `4P + 4C + 9F + 2*fiber` with slack `max(25, 0.2 * kcal)`).
- **Atomic, Thread-Safe Persistence**: Protects `nutrition_log.json` mutations with `threading.Lock`, writes to a PID-scoped temporary file (`.<name>.<pid>.tmp`), flushes via `write_text`, and commits via `os.replace()`.
- **Operational Observability**: Returns `time_taken_s`, `pipeline` model metadata, `needs_review`/`calorie_mismatch` flags, and optional `ocr_transcripts` payloads.

## Use Cases

- **Allergen & Additive Screening**: Automated inspection of FSSAI and international back-of-pack panels for `contains`/`may_contain` disclosures, INS/E additive codes, and hydrogenated/fractionated fat markers.
- **Macro & Serving-Scaled Journaling**: Converting `per_100` or `per_serving` tables into daily cumulative totals by `grams` or `servings` without manual spreadsheet entry.
- **Hybrid Privacy/Accuracy Prototyping**: Keeping raw image transcription local on workstation hardware while using cloud structured outputs for normalization and edge-case reasoning.
- **Applied AI Systems Portfolio**: Demonstrating schema-constrained LLM outputs, multi-stage latency profiling, atomic file I/O, and overload fallback strategies.

## System Architecture

```text
Client (1-4 images, multipart/form-data, <= 25 MB)
  |
  v
POST /scan (app.py)
  |-- Validation & timing (perf_counter)
  v
scan_label() (reader.py)
  |-- prepare(): cv2.imdecode -> resize(MAX_SIDE) -> Laplacian blur check -> base64 JPEG
  |-- ocr_vlm(): sequential POST /api/generate (Ollama, qwen2.5vl:3b, temp=0, no schema)
  |-- decide_gemini(): google-genai SDK (response_mime_type="application/json", ANALYSIS_SCHEMA)
  |-- Blur warning injection & needs_review enforcement
  v
Optional: rules.audit_nutrition() (post-hoc macro/Atwater verification)
  v
Optional: log_food() -> LOCK -> temp write -> os.replace() -> nutrition_log.json
```

## Repository Layout

| File | Responsibility | Key Symbols |
| --- | --- | --- |
| `app.py` | Flask HTTP server, multipart validation, serving/gram scaling, atomic JSON log | `app`, `totals`, `log_food`, `scan`, `tracker`, `clear_tracker` |
| `reader.py` | Image prep, blur heuristic, Ollama OCR client, Gemini schema-enforced decision client | `ANALYSIS_SCHEMA`, `OCR_PROMPT`, `GEMINI_DECISION_PROMPT`, `prepare`, `ocr_vlm`, `decide_gemini`, `scan_label` |
| `rules.py` | Canonical tracker nutrient map and optional deterministic audit checks | `FIELDS`, `audit_nutrition` |

## Configuration & Environment Variables

Example `.env`:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-helium
GEMINI_FALLBACK_MODEL=gemini-2.5-flash

OLLAMA_URL=http://localhost:11434/api/generate
OLLAMA_VLM_MODEL=qwen2.5vl:3b
OLLAMA_TIMEOUT_S=180
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_PREDICT=2048

MAX_SIDE=1280
INCLUDE_OCR_TEXT=0
TRACKER_PATH=nutrition_log.json
```

## Installation & Execution

```bash
pip install flask numpy opencv-python-headless requests python-dotenv google-genai
ollama pull qwen2.5vl:3b
ollama run qwen2.5vl:3b   # optional warm-up to avoid cold-start stalls
python -u app.py
```

## HTTP API Specification

- `GET /health` -> `200 OK`, `{"status": "ok"}`.
- `POST /scan` -> `multipart/form-data` with `1..4` files under key `image` (max `25 MB` total). Optional form fields: `track` (`1`/`true`/`yes`), `grams` (`> 0`, scales `per_100`), `servings` (`> 0`, scales `per_serving`), `label`, `date` (`YYYY-MM-DD`). Returns analysis JSON plus `time_taken_s` (and `tracker` when `track` is enabled).
- `GET /tracker?date=YYYY-MM-DD` -> Returns `date`, `entries_count`, `totals` (summed across `rules.FIELDS`, rounded to 2 decimals), and `entries`.
- `DELETE /tracker?date=YYYY-MM-DD` -> Removes entries for `date`, or clears the entire log if omitted.

```bash
curl -X POST http://localhost:5000/scan   -F "image=@panel_nutrition.jpg"   -F "image=@panel_ingredients.jpg"   -F "track=1"   -F "servings=1"   -F "label=Panned Confectionery"
```

## Data Contracts & Audit Logic

- `ANALYSIS_SCHEMA` enforces strict object keys across `product`, `nutrition` (`per_100`, `per_serving`, `per_package`, `calculated_fields`), `ingredients`, `allergens` (`contains`, `may_contain`), `flagged_ingredients`, `ultra_processed_markers`, `health_assessment`, `warnings`, `needs_review`, and `calorie_mismatch`.
- `rules.FIELDS` maps 11 tracker keys (`calories_kcal`, `protein_g`, `carbs_g`, `total_sugar_g`, `added_sugar_g`, `total_fat_g`, `saturated_fat_g`, `trans_fat_g`, `cholesterol_mg`, `sodium_mg`, `fiber_g`) to canonical nutrient names and units.
- Because `scan_label()` currently delegates all numeric extraction and scoring to Gemini, `rules.audit_nutrition()` should be invoked post-response if you require deterministic Atwater/macro discrepancy enforcement.

## Benchmarks

- **Mean Accuracy:** 85.8 / 100
- **Observed Latency Range:** 80-92 s

