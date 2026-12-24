import base64
import json
import os
import time
import cv2
import numpy as np
import requests
from nutrition_service import parse_nutrition

NUTRITION_FIELDS = [
    "calories_kcal",
    "protein_g",
    "carbs_g",
    "fat_g",
    "fiber_g",
    "sugar_g",
    "sodium_mg",
]

VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "raw_text": {"type": "string"},
        "nutrition": {
            "type": "object",
            "properties": {
                "calories_kcal": {"type": ["number", "null"]},
                "protein_g": {"type": ["number", "null"]},
                "carbs_g": {"type": ["number", "null"]},
                "fat_g": {"type": ["number", "null"]},
                "fiber_g": {"type": ["number", "null"]},
                "sugar_g": {"type": ["number", "null"]},
                "sodium_mg": {"type": ["number", "null"]},
            },
            "required": NUTRITION_FIELDS,
        },
        "healthy": {"type": "boolean"},
        "score": {"type": "integer"},
        "summary": {"type": "string"},
        "factors": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["raw_text", "nutrition", "healthy", "score", "summary", "factors"],
}


def _prep_image_b64(image_bytes: bytes, max_side: int = 1024) -> str:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("invalid image")

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def analyze_label_image(image_bytes: bytes) -> dict:
    start = time.perf_counter()
    image_b64 = _prep_image_b64(image_bytes)

    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    model = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b")

    prompt = (
        "Read this food nutrition label carefully. "
        "1) Put the readable label text in raw_text. "
        "2) Extract calories (kcal), protein (g), carbs (g), fat (g), fiber (g), sugar (g), and sodium (mg; convert g to mg if needed). Use null if not visible. "
        "3) Decide if the food is healthy based on calories, sugar, sodium, protein, and fiber. Give a score from 0 to 100, a short summary, and key factors."
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "format": VLM_SCHEMA,
        "options": {"temperature": 0},
    }

    resp = requests.post(url, json=payload, timeout=90)
    resp.raise_for_status()
    data = json.loads(resp.json().get("response", "{}"))

    raw_text = str(data.get("raw_text", "")).strip()
    regex_nut = parse_nutrition(raw_text)
    raw_nut = data.get("nutrition") if isinstance(data.get("nutrition"), dict) else {}

    nutrition = {}
    for field in NUTRITION_FIELDS:
        val = raw_nut.get(field)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            nutrition[field] = round(float(val), 2)
        else:
            nutrition[field] = regex_nut.get(field)

    score = data.get("score", 50)
    score = max(0, min(100, int(score))) if isinstance(score, (int, float)) else 50

    return {
        "text": raw_text,
        "nutrition": nutrition,
        "health_check": {
            "healthy": bool(data.get("healthy", False)),
            "score": score,
            "summary": str(data.get("summary", "")).strip(),
            "factors": [str(x) for x in data.get("factors", []) if isinstance(x, (str, int, float))],
            "provider": f"ollama:{model}",
        },
        "time_taken_s": round(time.perf_counter() - start, 3),
        "file_size_kb": round(len(image_bytes) / 1024, 2),
    }