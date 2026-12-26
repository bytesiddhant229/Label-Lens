"""OCR-only local VLM + Gemini-driven extraction, validation, and scoring."""
from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import requests

TEXT = {"type": ["string", "null"]}
LIST = {"type": "array", "items": {"type": "string"}}
CELL = {
    "type": "object",
    "properties": {"per_100": TEXT, "per_serving": TEXT},
    "required": ["per_100", "per_serving"],
}
NUTRIENTS = [
    "energy_kcal", "energy_kj", "protein", "carbohydrate", "total_sugar", "added_sugar",
    "fat", "saturated_fat", "trans_fat", "cholesterol", "sodium", "salt", "fiber",
]
NUM_COL = {
    "type": "object",
    "properties": {
        "calories_kcal": {"type": ["number", "null"]},
        "protein_g": {"type": ["number", "null"]},
        "carbs_g": {"type": ["number", "null"]},
        "total_sugar_g": {"type": ["number", "null"]},
        "added_sugar_g": {"type": ["number", "null"]},
        "total_fat_g": {"type": ["number", "null"]},
        "saturated_fat_g": {"type": ["number", "null"]},
        "trans_fat_g": {"type": ["number", "null"]},
        "cholesterol_mg": {"type": ["number", "null"]},
        "sodium_mg": {"type": ["number", "null"]},
        "fiber_g": {"type": ["number", "null"]},
    },
    "required": [
        "calories_kcal", "protein_g", "carbs_g", "total_sugar_g", "added_sugar_g",
        "total_fat_g", "saturated_fat_g", "trans_fat_g", "cholesterol_mg", "sodium_mg", "fiber_g",
    ],
}


def _object(properties: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties)}


ANALYSIS_SCHEMA = _object({
    "product": _object({
        "name": TEXT,
        "brand": TEXT,
        "category": TEXT,
        "form": {"type": "string", "enum": ["solid", "liquid"]},
        "serving_size": TEXT,
        "serving_g_or_ml": {"type": ["number", "null"]},
        "package_g_or_ml": {"type": ["number", "null"]},
    }),
    "nutrition": _object({
        "per_100": NUM_COL,
        "per_serving": NUM_COL,
        "per_package": {"type": ["object", "null"]},
        "calculated_fields": LIST,
    }),
    "ingredients": LIST,
    "allergens": _object({"contains": LIST, "may_contain": LIST}),
    "flagged_ingredients": {
        "type": "array",
        "items": _object({"ingredient": {"type": "string"}, "category": {"type": "string"}}),
    },
    "ultra_processed_markers": {"type": "boolean"},
    "health_assessment": _object({
        "healthy": {"type": ["boolean", "null"]},
        "score": {"type": ["number", "null"]},
        "verdict": {"type": "string"},
        "levels": _object({
            "total_sugar_g": TEXT,
            "saturated_fat_g": TEXT,
            "sodium_mg": TEXT,
            "total_fat_g": TEXT,
            "trans_fat_g": TEXT,
        }),
        "missing": LIST,
    }),
    "warnings": LIST,
    "needs_review": {"type": "boolean"},
    "calorie_mismatch": {"type": "boolean"},
})

OCR_PROMPT = """Extract ALL text from this food package image using pure OCR.
Transcribe every printed line, table row, column header, unit, percentage, ingredient,
and allergen note verbatim. Do not summarize, translate, calculate, or format as JSON."""

GEMINI_DECISION_PROMPT = """You are the sole decision, parsing, validation, and scoring engine for LabelLens.
Given ONLY the raw OCR text from the local VLM:
1. Parse and reconcile nutrition columns (per_100 vs per_serving; convert kJ->kcal if needed; convert salt*400->sodium if needed; scale missing column only when serving size is known).
2. Run Atwater/macro consistency checks, set calorie_mismatch, flag unreadable/blurry items, and populate warnings/needs_review.
3. Split ingredients cleanly, detect allergens (respecting "free from" negations), flag UPF/additives, and compute UK FSA-style health_assessment.
4. Never invent numbers absent from the OCR text.
Return strict JSON matching the schema."""


def prepare(image_bytes: bytes) -> Tuple[str, bool]:
    if not image_bytes:
        raise ValueError("Empty image.")
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Use JPEG, PNG, or WebP.")
    max_side = int(os.getenv("MAX_SIDE", "1280"))
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurry = float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 60.0
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Failed to encode image.")
    return base64.b64encode(buf.tobytes()).decode("utf-8"), blurry


def _parse_json(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(raw or "").strip(), flags=re.I)
    return json.loads(text)


def ocr_vlm(images_b64: List[str]) -> List[str]:
    """Step 1: Local VLM strips all text from the image via pure OCR."""
    timeout_s = float(os.getenv("OLLAMA_TIMEOUT_S", "180"))
    model = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b")
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    transcripts: List[str] = []

    for idx, b64 in enumerate(images_b64, start=1):
        response = requests.post(
            url,
            json={
                "model": model,
                "prompt": OCR_PROMPT,
                "images": [b64],
                "stream": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0,
                    "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096")),
                    "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "2048")),
                },
            },
            timeout=(10.0, timeout_s),
        )
        response.raise_for_status()
        text = (response.json().get("response") or "").strip()
        if not text:
            raise RuntimeError(f"OCR VLM returned empty text for image {idx}.")
        transcripts.append(f"[Image {idx}]\n{text}")
    return transcripts


def decide_gemini(transcripts: List[str], blurry_flags: List[bool]) -> Dict[str, Any]:
    """Step 2: Gemini performs all extraction, validation, allergen/UPF decisions, and JSON output."""
    from google import genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    client = genai.Client(api_key=api_key)

    blur_note = ""
    if any(blurry_flags):
        blur_note = "\nOCR quality note: One or more images appear blurry; set needs_review=true and add a retake warning."

    prompt = (
        GEMINI_DECISION_PROMPT
        + blur_note
        + "\n\nOCR_TEXT:\n"
        + "\n\n".join(transcripts)
    )
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_json_schema": ANALYSIS_SCHEMA,
        },
    )
    return _parse_json(response.text)


def scan_label(images: List[bytes]) -> Dict[str, Any]:
    prepared = [prepare(b) for b in images]
    encoded = [p[0] for p in prepared]
    blurry_flags = [p[1] for p in prepared]

    transcripts = ocr_vlm(encoded)
    result = decide_gemini(transcripts, blurry_flags)

    result.setdefault("warnings", [])
    if any(blurry_flags):
        msg = "A photo looks blurry; retake for higher accuracy."
        if msg not in result["warnings"]:
            result["warnings"].append(msg)
        result["needs_review"] = True

    result["pipeline"] = {
        "ocr": os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b"),
        "decision_and_json": os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
    }
    if os.getenv("INCLUDE_OCR_TEXT", "0").lower() in {"1", "true", "yes"}:
        result["ocr_transcripts"] = transcripts
    return result