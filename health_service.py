import json
import os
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

OLLAMA_SCHEMA = {
    "type": "object",
    "properties": {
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
    "required": ["nutrition", "healthy", "score", "summary", "factors"],
}


def _normalize_nutrition(raw: dict | None, fallback_text: str) -> dict:
    regex_nut = parse_nutrition(fallback_text)
    raw = raw if isinstance(raw, dict) else {}
    cleaned = {}
    for field in NUTRITION_FIELDS:
        val = raw.get(field)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            cleaned[field] = round(float(val), 2)
        else:
            cleaned[field] = regex_nut.get(field)
    return cleaned


def _fallback_evaluation(text: str) -> dict:
    nutrition = parse_nutrition(text)
    cal = nutrition.get("calories_kcal")
    sugar = nutrition.get("sugar_g")
    sodium = nutrition.get("sodium_mg")
    protein = nutrition.get("protein_g")

    factors = []
    score = 70
    if isinstance(cal, (int, float)) and cal > 350:
        factors.append(f"high calories ({cal} kcal)")
        score -= 15
    if isinstance(sugar, (int, float)) and sugar > 12:
        factors.append(f"high sugar ({sugar} g)")
        score -= 20
    if isinstance(sodium, (int, float)) and sodium > 500:
        factors.append(f"high sodium ({sodium} mg)")
        score -= 15
    if isinstance(protein, (int, float)) and protein >= 15:
        factors.append(f"good protein ({protein} g)")
        score += 10

    score = max(0, min(100, score))
    healthy = not any(f.startswith("high ") for f in factors)
    return {
        "nutrition": nutrition,
        "healthy": healthy,
        "score": score,
        "summary": "; ".join(factors) if factors else "Insufficient text for a full verdict.",
        "factors": factors,
        "provider": "fallback",
    }


def evaluate_ocr_with_llm(text: str) -> dict:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    prompt = (
        "You are a nutrition label evaluator. From the text below, fix typos, "
        "extract calories (kcal), protein (g), carbs (g), fat (g), fiber (g), sugar (g), and sodium (mg "
        "— convert grams of sodium to mg if needed; use null if missing), and evaluate whether the food "
        "is healthy based on calories, macros, sugar, sodium, fiber, and ingredients.\n"
        f"Text:\n{text[:1200]}"
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": OLLAMA_SCHEMA,
        "options": {"temperature": 0},
    }

    try:
        resp = requests.post(url, json=payload, timeout=45)
        resp.raise_for_status()
        data = json.loads(resp.json().get("response", "{}"))

        nutrition = _normalize_nutrition(data.get("nutrition"), text)
        score = data.get("score", 50)
        score = max(0, min(100, int(score))) if isinstance(score, (int, float)) else 50
        factors = [str(x) for x in data.get("factors", []) if isinstance(x, (str, int, float))]

        return {
            "nutrition": nutrition,
            "healthy": bool(data.get("healthy", False)),
            "score": score,
            "summary": str(data.get("summary", "")).strip(),
            "factors": factors,
            "provider": f"ollama:{model}",
        }
    except Exception:
        return _fallback_evaluation(text)