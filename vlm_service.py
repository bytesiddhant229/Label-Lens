import base64
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import requests
from health_service import evaluate_health_rule_based
from ingredient_service import analyze_ingredients, extract_allergens_from_text
from nutrition_service import (
    NUTRITION_FIELDS,
    build_nutrition_views,
    extract_serving_metadata,
    normalize_nutrition_dict,
    reconcile_basis,
    validate_per_100g_sanity,
)

BOILERPLATE_PHRASES = (
    "for other units",
    "other units",
)

CACHE_PATH = Path(os.getenv("LABELLENS_CACHE_PATH", ".cache/scan_cache.json"))
CACHE_VERSION = "v2"
MAX_CACHE_ENTRIES = 200

VLM_SCHEMA = {
    "type": "object",
    "properties": {
        "product": {
            "type": "object",
            "properties": {
                "category": {"type": ["string", "null"]},
                "product_name": {"type": ["string", "null"]},
                "brand": {"type": ["string", "null"]},
                "serving_size_g": {"type": ["number", "null"]},
                "package_weight_g": {"type": ["number", "null"]},
                "servings_per_package": {"type": ["number", "null"]},
            },
            "required": [
                "category",
                "product_name",
                "brand",
                "serving_size_g",
                "package_weight_g",
                "servings_per_package",
            ],
        },
        "basis": {"type": "string"},
        "raw_text": {"type": "string"},
        "nutrition": {
            "type": "object",
            "properties": {k: {"type": ["number", "null"]} for k in NUTRITION_FIELDS},
            "required": NUTRITION_FIELDS,
        },
        "ingredients": {"type": "array", "items": {"type": "string"}},
        "allergens": {"type": "array", "items": {"type": "string"}},
        "missing_information": {"type": "array", "items": {"type": "string"}},
        "uncertain_fields": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "product",
        "basis",
        "raw_text",
        "nutrition",
        "ingredients",
        "allergens",
        "missing_information",
        "uncertain_fields",
    ],
}


def _safe_parse_json_response(raw_response: str) -> Dict[str, Any]:
    text = (raw_response or "").strip()
    if not text:
        return {}
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError as exc:
        # 1. Remove trailing incomplete escape backslash if truncated mid-escape
        candidates = []
        trimmed = re.sub(r"\\+$", "", text)

        # 2. Try closing an open string + balancing brackets/braces
        for suffix in ('"', '"}', '"]}', '"}}'):
            cand = trimmed + suffix
            cand = re.sub(r",\s*([}\]])", r"\1", cand)
            open_braces = cand.count("{") - cand.count("}")
            open_brackets = cand.count("[") - cand.count("]")
            if open_brackets > 0:
                cand += "]" * open_brackets
            if open_braces > 0:
                cand += "}" * open_braces
            candidates.append(cand)

        # 3. Walk backwards to the last comma/newline before the error position and close
        cut_pos = min(len(trimmed), getattr(exc, "pos", len(trimmed)))
        prefix = trimmed[:cut_pos]
        last_comma = max(prefix.rfind(","), prefix.rfind("\n"))
        if last_comma > 0:
            base_cut = re.sub(r",\s*$", "", prefix[:last_comma])
            open_braces = base_cut.count("{") - base_cut.count("}")
            open_brackets = base_cut.count("[") - base_cut.count("]")
            if open_brackets > 0:
                base_cut += "]" * open_brackets
            if open_braces > 0:
                base_cut += "}" * open_braces
            candidates.append(base_cut)

        for cand in candidates:
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict):
                    missing = list(parsed.get("missing_information") or [])
                    missing.append(f"vlm_json_repaired:{exc.msg}")
                    parsed["missing_information"] = missing
                    return parsed
            except Exception:
                continue

        raise ValueError(f"Invalid VLM JSON response ({exc}): {text[:300]}") from exc


def _make_cache_key(image_bytes: bytes, model: str, max_side: int) -> str:
    digest = hashlib.sha256(image_bytes).hexdigest()
    raw = f"{CACHE_VERSION}:{model}:{max_side}:{digest}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _load_cache() -> Dict[str, Any]:
    if not CACHE_PATH.exists():
        return {}
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: Dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if len(cache) > MAX_CACHE_ENTRIES:
        keys = list(cache.keys())[-MAX_CACHE_ENTRIES:]
        cache = {k: cache[k] for k in keys}
    CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")


def _clean_audit_list(items: Optional[list]) -> List[str]:
    cleaned: List[str] = []
    for item in items or []:
        s = str(item).strip()
        if not s:
            continue
        if any(phrase in s.lower() for phrase in BOILERPLATE_PHRASES):
            continue
        if s not in cleaned:
            cleaned.append(s)
    return cleaned


def _canonicalize_field_name(raw_name: str) -> Optional[str]:
    key = re.sub(r"[^a-z0-9]+", "_", raw_name.strip().lower()).strip("_")
    aliases = {
        "energy": "calories_kcal",
        "calories": "calories_kcal",
        "calories_kcal": "calories_kcal",
        "protein": "protein_g",
        "protein_g": "protein_g",
        "carbohydrate": "carbs_g",
        "carbohydrates": "carbs_g",
        "carbs": "carbs_g",
        "carbs_g": "carbs_g",
        "total_sugar": "total_sugar_g",
        "total_sugars": "total_sugar_g",
        "total_sugar_g": "total_sugar_g",
        "added_sugar": "added_sugar_g",
        "added_sugars": "added_sugar_g",
        "added_sugar_g": "added_sugar_g",
        "total_fat": "total_fat_g",
        "fat": "total_fat_g",
        "total_fat_g": "total_fat_g",
        "saturated_fat": "saturated_fat_g",
        "saturated_fat_g": "saturated_fat_g",
        "trans_fat": "trans_fat_g",
        "trans_fat_g": "trans_fat_g",
        "cholesterol": "cholesterol_mg",
        "cholesterol_mg": "cholesterol_mg",
        "sodium": "sodium_mg",
        "sodium_mg": "sodium_mg",
        "fiber": "fiber_g",
        "dietary_fiber": "fiber_g",
        "fiber_g": "fiber_g",
    }
    return aliases.get(key)


def _prep_image_b64(image_bytes: bytes, max_side: int = 768) -> tuple[str, Dict[str, Any]]:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("invalid image")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blurry = laplacian_var < 60.0

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        img = cv2.resize(
            img,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA,
        )

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise ValueError("failed to encode image")
    return base64.b64encode(buf.tobytes()).decode("utf-8"), {
        "blur_variance": round(laplacian_var, 2),
        "is_blurry": blurry,
    }


def assemble_analysis_payload(
    raw_text: str,
    product_meta: Optional[Dict[str, Any]] = None,
    raw_nutrition: Optional[Dict[str, Any]] = None,
    basis_hint: Optional[str] = None,
    raw_ingredients: Any = None,
    raw_allergens: Any = None,
    uncertain_fields: Optional[list] = None,
    extra_missing: Optional[list] = None,
    ocr_confidence: float = 0.75,
    time_taken_s: float = 0.0,
    file_size_kb: float = 0.0,
) -> Dict[str, Any]:
    meta_text = extract_serving_metadata(raw_text)
    prod = product_meta if isinstance(product_meta, dict) else {}

    serving_size_g = (
        prod.get("serving_size_g")
        if isinstance(prod.get("serving_size_g"), (int, float))
        else meta_text["serving_size_g"]
    )
    package_weight_g = (
        prod.get("package_weight_g")
        if isinstance(prod.get("package_weight_g"), (int, float))
        else meta_text["package_weight_g"]
    )
    servings_per_package = (
        prod.get("servings_per_package")
        if isinstance(prod.get("servings_per_package"), (int, float))
        else meta_text["servings_per_package"]
    )

    def _clean_str_or_none(v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s if s else None

    product = {
        "category": _clean_str_or_none(prod.get("category")),
        "product_name": _clean_str_or_none(prod.get("product_name")),
        "brand": _clean_str_or_none(prod.get("brand")),
        "serving_size_g": serving_size_g,
        "package_weight_g": package_weight_g,
        "servings_per_package": servings_per_package,
    }

    extracted = normalize_nutrition_dict(raw_nutrition, fallback_text=raw_text)
    basis = reconcile_basis(raw_text, basis_hint, extracted)
    nutrition = build_nutrition_views(
        extracted=extracted,
        basis=basis,
        serving_size_g=serving_size_g,
        package_weight_g=package_weight_g,
        servings_per_package=servings_per_package,
    )

    sanity_issues = validate_per_100g_sanity(nutrition["per_100g"])

    ing_analysis = analyze_ingredients(raw_ingredients, raw_text=raw_text)
    raw_all_list = [str(a).strip().lower() for a in (raw_allergens or []) if str(a).strip()]
    has_allergen_cue = bool(
        raw_all_list
        or re.search(r"\b(?:allergen|contains|may\s+contain)\b", raw_text or "", flags=re.IGNORECASE)
    )
    explicit_allergens = extract_allergens_from_text(
        " ".join(raw_all_list) + " " + (raw_text or "")
    ) if has_allergen_cue else []
    # Only keep ingredient-derived allergens if ingredients were actually visible
    ing_allergens = ing_analysis["allergens"] if ing_analysis["ingredients"] else []
    allergens = sorted(set(ing_allergens) | set(explicit_allergens))

    health_assessment = evaluate_health_rule_based(
        nutrition_per_100g=nutrition["per_100g"],
        processing_indicators=ing_analysis["processing_indicators"],
    )

    missing_info: List[str] = []
    for item in _clean_audit_list(extra_missing):
        canon = _canonicalize_field_name(item)
        if canon and nutrition["per_100g"].get(canon) is not None:
            continue
        missing_info.append(item)

    if basis in {"per_100g", "per_100ml", "unknown"}:
        for k, v in nutrition["per_100g"].items():
            if v is None:
                missing_info.append(f"nutrition.{k}")
    if serving_size_g is None:
        missing_info.append("serving_size_g")
    if not ing_analysis["ingredients"]:
        missing_info.append("ingredients")

    uncertain: List[str] = []
    for item in _clean_audit_list(uncertain_fields):
        canon = _canonicalize_field_name(item)
        if canon and nutrition["per_100g"].get(canon) is not None and not sanity_issues:
            continue
        uncertain.append(item)

    for issue in sanity_issues:
        if issue not in uncertain:
            uncertain.append(issue)

    non_null_nut = sum(1 for v in nutrition["per_100g"].values() if v is not None)
    nut_conf = round(
        max(
            0.1,
            min(
                1.0,
                (non_null_nut / len(NUTRITION_FIELDS))
                * (0.7 if sanity_issues else (0.8 if uncertain else 1.0)),
            ),
        ),
        2,
    )
    if not ing_analysis["ingredients"]:
        missing_info.append("allergens")
    serving_conf = 0.9 if serving_size_g is not None else 0.2
    ing_conf = 0.85 if ing_analysis["ingredients"] else 0.1
    allergen_conf = 0.85 if allergens else (0.4 if ing_analysis["ingredients"] else 0.1)
    overall_conf = round(
        (ocr_confidence + nut_conf + serving_conf + ing_conf + allergen_conf) / 5.0,
        2,
    )

    return {
        "product": product,
        "nutrition": nutrition,
        "ingredients": ing_analysis["ingredients"],
        "flagged_ingredients": ing_analysis["flagged_ingredients"],
        "processing_indicators": ing_analysis["processing_indicators"],
        "allergens": allergens,
        "health_assessment": health_assessment,
        "confidence": {
            "overall": overall_conf,
            "ocr_extraction": round(ocr_confidence, 2),
            "nutrition_extraction": nut_conf,
            "serving_size_identification": serving_conf,
            "ingredient_extraction": ing_conf,
            "allergen_identification": allergen_conf,
            "uncertain_fields": uncertain,
        },
        "missing_information": sorted(set(missing_info)),
        "ocr_text": raw_text,
        "text": raw_text,
        "time_taken_s": time_taken_s,
        "file_size_kb": file_size_kb,
    }


def analyze_label_image(image_bytes: bytes, use_cache: bool = True) -> Dict[str, Any]:
    start = time.perf_counter()
    max_side = int(os.getenv("LABELLENS_MAX_SIDE", "640"))
    url = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
    model = os.getenv("OLLAMA_VLM_MODEL", "qwen2.5vl:3b")

    cache_key = _make_cache_key(image_bytes, model, max_side)
    if use_cache:
        cache = _load_cache()
        if cache_key in cache:
            cached = dict(cache[cache_key])
            cached["cached"] = True
            cached["time_taken_s"] = 0.0
            return cached

    image_b64, quality = _prep_image_b64(image_bytes, max_side=max_side)

    prompt = (
        "Read this food label strictly from visible pixels. Do NOT guess, infer, or hallucinate. "
        "If no Ingredients section is visible in the image, return ingredients as [] and do NOT list ingredients in raw_text. "
        "If no Contains/May Contain/Allergen text is visible in the image, return allergens as []. "
        "If brand/product_name/category are not visible, return null (not empty string). "
        "Do NOT convert zero to null. Check the table header first: if it says 'Per 100 g', set basis to 'per_100g' even if serving_size_g is 20 g. "
        "Distinguish total_sugar_g from added_sugar_g, and sodium_mg from salt. "
        "Keep raw_text concise (only visible lines), with NO duplicate ingredients. "
        "Only list genuinely missing or illegible fields in missing_information and uncertain_fields (never 'for other units')."
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        "format": VLM_SCHEMA,
        "options": {
            "temperature": 0,
            "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "2048")),
            "num_predict": int(os.getenv("OLLAMA_NUM_PREDICT", "900")),
            "repeat_penalty": float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.15")),
        },
    }

    timeout_s = float(os.getenv("OLLAMA_TIMEOUT_S", "180"))
    resp = requests.post(url, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    data = _safe_parse_json_response(resp.json().get("response", "{}"))

    extra_missing = list(data.get("missing_information") or [])
    if quality["is_blurry"]:
        extra_missing.append(
            f"image_blur_detected (laplacian_var={quality['blur_variance']})"
        )

    ocr_conf = 0.45 if quality["is_blurry"] else 0.85
    elapsed = round(time.perf_counter() - start, 3)

    result = assemble_analysis_payload(
        raw_text=str(data.get("raw_text", "")).strip(),
        product_meta=data.get("product"),
        raw_nutrition=data.get("nutrition"),
        basis_hint=data.get("basis"),
        raw_ingredients=data.get("ingredients"),
        raw_allergens=data.get("allergens"),
        uncertain_fields=data.get("uncertain_fields"),
        extra_missing=extra_missing,
        ocr_confidence=ocr_conf,
        time_taken_s=elapsed,
        file_size_kb=round(len(image_bytes) / 1024, 2),
    )
    result["cached"] = False

    if use_cache:
        cache = _load_cache()
        cache[cache_key] = result
        _save_cache(cache)

    return result