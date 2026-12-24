import re
from typing import Any, Dict, List, Optional

NUTRITION_FIELDS = [
    "calories_kcal",
    "protein_g",
    "carbs_g",
    "total_sugar_g",
    "added_sugar_g",
    "total_fat_g",
    "saturated_fat_g",
    "trans_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "fiber_g",
]

VALID_BASES = {"per_100g", "per_100ml", "per_serving", "per_package", "unknown"}

PATTERNS = {
    "calories_kcal": r"(?:energy|calories?)[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(?:kcal|cal)?",
    "protein_g": r"protein[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "carbs_g": r"(?:total\s+carbohydrate|carbohydrate|carbs?)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "total_sugar_g": r"(?:total\s+sugars?|sugars?)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "added_sugar_g": r"(?:added\s+sugars?|added\s+sugar)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "total_fat_g": r"(?:total\s+fat|fat)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "saturated_fat_g": r"(?:saturated\s+fat|sat\.?\s*fat)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "trans_fat_g": r"(?:trans\s+fat|trans\s+fatty\s+acids?)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
    "cholesterol_mg": r"cholesterol[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(?:mg|g)?",
    "sodium_mg": r"sodium[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(?:mg|g)?",
    "fiber_g": r"(?:dietary\s+)?fib(?:er|re)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*g",
}


def _to_float_or_none(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"", "na", "n/a", "null", "none", "-", "--", "trace", "traces"}:
            return None
        match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
        if match:
            return float(match.group(1))
    return None


def detect_basis(text: str, explicit_basis: Optional[str] = None) -> str:
    if explicit_basis:
        normalized = explicit_basis.strip().lower().replace(" ", "_").replace("-", "_")
        if normalized in VALID_BASES:
            return normalized

    low = re.sub(r"\s+", " ", (text or "").lower())
    if "per 100 ml" in low or "per 100ml" in low or "/100ml" in low:
        return "per_100ml"
    if "per 100 g" in low or "per 100g" in low or "/100g" in low:
        return "per_100g"
    if "per serving" in low or "serving size" in low:
        return "per_serving"
    if "per pack" in low or "per package" in low or "whole pack" in low:
        return "per_package"
    return "unknown"


def reconcile_basis(
    raw_text: str,
    basis_hint: Optional[str],
    extracted: Dict[str, Optional[float]],
) -> str:
    detected = detect_basis(raw_text, basis_hint)
    low = re.sub(r"\s+", " ", (raw_text or "").lower())

    explicit_100g = any(tok in low for tok in ("per 100 g", "per 100g", "/100g"))
    explicit_100ml = any(tok in low for tok in ("per 100 ml", "per 100ml", "/100ml"))

    if explicit_100g and detected in {"per_serving", "per_package", "unknown"}:
        return "per_100g"
    if explicit_100ml and detected in {"per_serving", "per_package", "unknown"}:
        return "per_100ml"

    cal = extracted.get("calories_kcal")
    carbs = extracted.get("carbs_g")
    sugar = extracted.get("total_sugar_g")
    if detected == "per_serving" and (
        (isinstance(cal, (int, float)) and cal > 900)
        or (isinstance(carbs, (int, float)) and carbs > 100)
        or (isinstance(sugar, (int, float)) and sugar > 100)
    ):
        return "per_100g"

    return detected


def validate_per_100g_sanity(per_100g: Dict[str, Optional[float]]) -> List[str]:
    issues: List[str] = []
    cal = per_100g.get("calories_kcal")
    if isinstance(cal, (int, float)) and (cal < 0 or cal > 950):
        issues.append(f"implausible_per_100g_calories:{cal}")

    macro_fields = (
        "protein_g",
        "carbs_g",
        "total_sugar_g",
        "added_sugar_g",
        "total_fat_g",
        "saturated_fat_g",
        "trans_fat_g",
        "fiber_g",
    )
    for field in macro_fields:
        val = per_100g.get(field)
        if isinstance(val, (int, float)) and (val < 0 or val > 105):
            issues.append(f"implausible_per_100g_{field}:{val}")

    added = per_100g.get("added_sugar_g")
    total_sugar = per_100g.get("total_sugar_g")
    if (
        isinstance(added, (int, float))
        and isinstance(total_sugar, (int, float))
        and added > total_sugar + 0.5
    ):
        issues.append("added_sugar_exceeds_total_sugar")

    sat = per_100g.get("saturated_fat_g")
    fat = per_100g.get("total_fat_g")
    if (
        isinstance(sat, (int, float))
        and isinstance(fat, (int, float))
        and sat > fat + 0.5
    ):
        issues.append("saturated_fat_exceeds_total_fat")

    return issues


def extract_serving_metadata(text: str) -> Dict[str, Optional[float]]:
    low = re.sub(r"\s+", " ", (text or "").lower())

    serving_size_g = None
    m_serv = re.search(r"serving\s*size[^0-9]{0,25}(\d+(?:\.\d+)?)\s*(g|ml)\b", low)
    if m_serv:
        serving_size_g = round(float(m_serv.group(1)), 3)

    package_weight_g = None
    m_pkg = re.search(
        r"(?:net\s*(?:wt|weight|contents?)|pack\s*weight|total\s*weight)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(g|ml)\b",
        low,
    )
    if m_pkg:
        package_weight_g = round(float(m_pkg.group(1)), 3)

    servings_per_package = None
    m_cnt = re.search(
        r"(?:servings?\s*per\s*(?:pack|package|container)|no\.?\s*of\s*servings)[^0-9]{0,20}(\d+(?:\.\d+)?)",
        low,
    )
    if m_cnt:
        servings_per_package = round(float(m_cnt.group(1)), 3)

    if servings_per_package is None and serving_size_g and package_weight_g and serving_size_g > 0:
        servings_per_package = round(package_weight_g / serving_size_g, 3)

    return {
        "serving_size_g": serving_size_g,
        "package_weight_g": package_weight_g,
        "servings_per_package": servings_per_package,
    }


def parse_nutrition(text: str) -> Dict[str, Optional[float]]:
    low = re.sub(r"\s+", " ", (text or "").lower())
    parsed: Dict[str, Optional[float]] = {}

    for key, pattern in PATTERNS.items():
        match = re.search(pattern, low)
        if not match:
            parsed[key] = None
            continue
        val = float(match.group(1))
        matched_str = match.group(0)
        if (
            key in {"sodium_mg", "cholesterol_mg"}
            and re.search(r"\d\s*g\b", matched_str)
            and "mg" not in matched_str
        ):
            val *= 1000.0
        parsed[key] = round(val, 3)

    return parsed


def normalize_nutrition_dict(
    raw: Optional[Dict[str, Any]],
    fallback_text: str = "",
) -> Dict[str, Optional[float]]:
    fallback = parse_nutrition(fallback_text) if fallback_text else {}
    raw = raw if isinstance(raw, dict) else {}

    alias_map = {
        "calories_kcal": ["calories_kcal", "energy_kcal", "calories", "energy"],
        "protein_g": ["protein_g", "protein"],
        "carbs_g": ["carbs_g", "carbohydrates_g", "total_carbohydrates_g", "carbs"],
        "total_sugar_g": ["total_sugar_g", "total_sugars_g", "sugars_g", "sugar_g"],
        "added_sugar_g": ["added_sugar_g", "added_sugars_g", "added_sugar"],
        "total_fat_g": ["total_fat_g", "fat_g", "fat"],
        "saturated_fat_g": ["saturated_fat_g", "sat_fat_g", "saturated_fat"],
        "trans_fat_g": ["trans_fat_g", "trans_fat"],
        "cholesterol_mg": ["cholesterol_mg", "cholesterol"],
        "sodium_mg": ["sodium_mg", "sodium"],
        "fiber_g": ["fiber_g", "dietary_fiber_g", "fibre_g", "fiber"],
    }

    normalized: Dict[str, Optional[float]] = {}
    for field in NUTRITION_FIELDS:
        val = None
        for alias in alias_map[field]:
            if alias in raw and raw[alias] is not None:
                val = _to_float_or_none(raw[alias])
                break
        if val is None:
            val = fallback.get(field)
        normalized[field] = round(val, 3) if isinstance(val, (int, float)) else None
    return normalized


def scale_nutrition(
    values: Dict[str, Optional[float]],
    factor: float,
) -> Dict[str, Optional[float]]:
    scaled: Dict[str, Optional[float]] = {}
    for field in NUTRITION_FIELDS:
        v = values.get(field)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            scaled[field] = round(float(v) * factor, 3)
        else:
            scaled[field] = None
    return scaled


def build_nutrition_views(
    extracted: Dict[str, Optional[float]],
    basis: str,
    serving_size_g: Optional[float],
    package_weight_g: Optional[float],
    servings_per_package: Optional[float],
) -> Dict[str, Any]:
    per_100g: Dict[str, Optional[float]] = {k: None for k in NUTRITION_FIELDS}
    per_serving: Dict[str, Optional[float]] = {}
    per_package: Dict[str, Optional[float]] = {}

    effective_basis = basis if basis in VALID_BASES else "unknown"

    if effective_basis in {"per_100g", "per_100ml"}:
        per_100g = dict(extracted)
        if isinstance(serving_size_g, (int, float)) and serving_size_g > 0:
            per_serving = scale_nutrition(per_100g, serving_size_g / 100.0)
        if isinstance(package_weight_g, (int, float)) and package_weight_g > 0:
            per_package = scale_nutrition(per_100g, package_weight_g / 100.0)
        elif (
            isinstance(servings_per_package, (int, float))
            and servings_per_package > 0
            and per_serving
        ):
            per_package = scale_nutrition(per_serving, servings_per_package)
    elif effective_basis == "per_serving":
        per_serving = dict(extracted)
        if isinstance(serving_size_g, (int, float)) and serving_size_g > 0:
            per_100g = scale_nutrition(per_serving, 100.0 / serving_size_g)
        if isinstance(servings_per_package, (int, float)) and servings_per_package > 0:
            per_package = scale_nutrition(per_serving, servings_per_package)
        elif (
            isinstance(package_weight_g, (int, float))
            and package_weight_g > 0
            and serving_size_g
        ):
            per_package = scale_nutrition(per_serving, package_weight_g / serving_size_g)
    elif effective_basis == "per_package":
        per_package = dict(extracted)
        if isinstance(package_weight_g, (int, float)) and package_weight_g > 0:
            per_100g = scale_nutrition(per_package, 100.0 / package_weight_g)
        if isinstance(servings_per_package, (int, float)) and servings_per_package > 0:
            per_serving = scale_nutrition(per_package, 1.0 / servings_per_package)
    else:
        per_100g = dict(extracted)

    return {
        "basis": effective_basis,
        "per_100g": per_100g,
        "per_serving": per_serving,
        "per_package": per_package,
    }