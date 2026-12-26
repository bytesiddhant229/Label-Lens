"""Shared nutrition field schema and optional post-LLM audit helpers."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

FIELDS: Dict[str, Tuple[str, str]] = {
    "calories_kcal": ("energy_kcal", "kcal"),
    "protein_g": ("protein", "g"),
    "carbs_g": ("carbohydrate", "g"),
    "total_sugar_g": ("total_sugar", "g"),
    "added_sugar_g": ("added_sugar", "g"),
    "total_fat_g": ("fat", "g"),
    "saturated_fat_g": ("saturated_fat", "g"),
    "trans_fat_g": ("trans_fat", "g"),
    "cholesterol_mg": ("cholesterol", "mg"),
    "sodium_mg": ("sodium", "mg"),
    "fiber_g": ("fiber", "g"),
}


def audit_nutrition(nutrition: Dict[str, Any]) -> List[str]:
    """Optional sanity checks you can call after Gemini returns JSON."""
    issues: List[str] = []
    per_100 = nutrition.get("per_100") or {}

    macro_sum = sum(float(per_100.get(k) or 0.0) for k in ("protein_g", "carbs_g", "total_fat_g"))
    if macro_sum > 105.0:
        issues.append("per_100: protein + carbs + fat exceeds 105 g")

    cal: Optional[float] = per_100.get("calories_kcal")
    if cal is not None and cal > 910.0:
        issues.append("per_100: energy exceeds 910 kcal")

    p = per_100.get("protein_g")
    c = per_100.get("carbs_g")
    f = per_100.get("total_fat_g")
    fib = float(per_100.get("fiber_g") or 0.0)
    if None not in (p, c, f, cal):
        low = 4.0 * float(p) + 4.0 * max(float(c) - fib, 0.0) + 9.0 * float(f)
        high = 4.0 * float(p) + 4.0 * float(c) + 9.0 * float(f) + 2.0 * fib
        slack = max(25.0, 0.2 * float(cal))
        if not (low - slack <= float(cal) <= high + slack):
            issues.append(f"per_100: energy {cal} kcal does not match macros")

    return issues