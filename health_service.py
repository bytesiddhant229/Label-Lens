from typing import Any, Dict, List, Optional

REFERENCE_STANDARDS = {
    "basis": "per_100g_or_ml_assessment",
    "sources": [
        "FSSAI Food Safety and Standards (Labelling and Display) Regulations (India)",
        "ICMR-NIN Dietary Guidelines for Indians",
        "WHO Guideline: Sugars intake for adults and children / Saturated and trans-fatty acids",
    ],
    "note": "Score bands (0-100) are application-defined categories for transparency, not official FSSAI ratings.",
}

WEIGHTS = {
    "added_sugar": 0.22,
    "total_sugar": 0.14,
    "saturated_fat": 0.18,
    "trans_fat": 0.16,
    "sodium": 0.12,
    "fiber": 0.10,
    "protein": 0.08,
}


def _num(d: Dict[str, Any], key: str) -> Optional[float]:
    val = d.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _score_added_sugar(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v <= 5:
        return 100.0
    if v <= 15:
        return 70.0
    if v <= 25:
        return 40.0
    return 10.0


def _score_total_sugar(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v <= 10:
        return 100.0
    if v <= 22.5:
        return 65.0
    if v <= 40:
        return 30.0
    return 10.0


def _score_saturated_fat(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v <= 1.5:
        return 100.0
    if v <= 5.0:
        return 65.0
    if v <= 12.0:
        return 30.0
    return 5.0


def _score_trans_fat(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v <= 0.1:
        return 100.0
    if v <= 0.5:
        return 55.0
    return 0.0


def _score_sodium(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v <= 120:
        return 100.0
    if v <= 400:
        return 80.0
    if v <= 800:
        return 45.0
    return 15.0


def _score_fiber(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v >= 6.0:
        return 100.0
    if v >= 3.0:
        return 75.0
    if v >= 1.5:
        return 50.0
    return 25.0


def _score_protein(v: Optional[float]) -> Optional[float]:
    if v is None:
        return None
    if v >= 15.0:
        return 100.0
    if v >= 8.0:
        return 75.0
    if v >= 4.0:
        return 50.0
    return 25.0


def _classification(score: float) -> str:
    if score >= 80:
        return "Better nutritional profile"
    if score >= 60:
        return "Moderately good nutritional profile"
    if score >= 40:
        return "Needs moderation"
    if score >= 20:
        return "Poor nutritional profile"
    return "Very poor nutritional profile"


def trans_fat_ok(trans_fat: Optional[float]) -> bool:
    if trans_fat is None:
        return True
    return trans_fat <= 0.5


def evaluate_health_rule_based(
    nutrition_per_100g: Dict[str, Optional[float]],
    processing_indicators: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    sub_scores = {
        "added_sugar": _score_added_sugar(_num(nutrition_per_100g, "added_sugar_g")),
        "total_sugar": _score_total_sugar(_num(nutrition_per_100g, "total_sugar_g")),
        "saturated_fat": _score_saturated_fat(_num(nutrition_per_100g, "saturated_fat_g")),
        "trans_fat": _score_trans_fat(_num(nutrition_per_100g, "trans_fat_g")),
        "sodium": _score_sodium(_num(nutrition_per_100g, "sodium_mg")),
        "fiber": _score_fiber(_num(nutrition_per_100g, "fiber_g")),
        "protein": _score_protein(_num(nutrition_per_100g, "protein_g")),
    }

    weighted_sum = 0.0
    weight_total = 0.0
    missing_metrics: List[str] = []

    for metric, weight in WEIGHTS.items():
        score = sub_scores[metric]
        if score is None:
            missing_metrics.append(metric)
        else:
            weighted_sum += score * weight
            weight_total += weight

    final_score = round(weighted_sum / weight_total, 1) if weight_total > 0 else 0.0
    classification = _classification(final_score)

    positive_factors: List[str] = []
    negative_factors: List[str] = []
    warnings: List[str] = []

    protein = _num(nutrition_per_100g, "protein_g")
    fiber = _num(nutrition_per_100g, "fiber_g")
    total_sugar = _num(nutrition_per_100g, "total_sugar_g")
    added_sugar = _num(nutrition_per_100g, "added_sugar_g")
    sat_fat = _num(nutrition_per_100g, "saturated_fat_g")
    trans_fat = _num(nutrition_per_100g, "trans_fat_g")
    sodium = _num(nutrition_per_100g, "sodium_mg")
    calories = _num(nutrition_per_100g, "calories_kcal")

    if protein is not None and protein >= 8:
        positive_factors.append(f"Moderate/high protein ({protein} g per 100g)")
    if fiber is not None and fiber >= 3:
        positive_factors.append(f"Supports fiber intake ({fiber} g per 100g)")
    if sodium is not None and sodium <= 120:
        positive_factors.append(f"Low sodium ({sodium} mg per 100g)")

    if total_sugar is not None and total_sugar > 22.5:
        negative_factors.append(f"High total sugar ({total_sugar} g per 100g)")
    if added_sugar is not None and added_sugar > 15:
        negative_factors.append(f"High added sugar ({added_sugar} g per 100g)")
    if sat_fat is not None and sat_fat > 5.0:
        negative_factors.append(f"High saturated fat ({sat_fat} g per 100g)")
    if trans_fat is not None and trans_fat > 0.2:
        negative_factors.append(f"Trans fat present ({trans_fat} g per 100g); evaluate separately")
        warnings.append("Contains measurable trans fat; limit intake.")
    if sodium is not None and sodium > 600:
        negative_factors.append(f"High sodium ({sodium} mg per 100g)")

    if calories is not None and calories > 950:
        warnings.append(
            f"Unusually high calories ({calories} kcal per 100g); verify basis (per_100g vs per_serving) and OCR."
        )
    elif calories is not None and calories > 400:
        warnings.append(
            f"Energy-dense ({calories} kcal per 100g); calories alone do not determine healthiness."
        )

    proc = processing_indicators or {}
    if proc.get("ultra_processed_flag"):
        warnings.append(
            "Ingredient processing indicators detected (reported separately from nutrition score)."
        )

    # Guardrail: prevent high-sodium or high-saturated-fat snacks from being marked healthy
    high_sodium_breach = sodium is not None and sodium > 600
    high_sat_fat_breach = sat_fat is not None and sat_fat > 5.0
    healthy = (
        final_score >= 60
        and trans_fat_ok(trans_fat)
        and not high_sodium_breach
        and not high_sat_fat_breach
    )
    if (high_sodium_breach or high_sat_fat_breach) and final_score >= 60:
        warnings.append(
            "Marked non-healthy due to FSSAI/WHO-level high sodium (>600 mg/100g) or saturated fat (>5 g/100g)."
        )

    explanation = (
        f"Deterministic rule-based score {final_score}/100 ({classification}) "
        f"computed over {len(WEIGHTS) - len(missing_metrics)}/{len(WEIGHTS)} available nutrient metrics."
    )

    return {
        "score": final_score,
        "classification": classification,
        "healthy": healthy,
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
        "warnings": warnings,
        "explanation": explanation,
        "sub_scores": sub_scores,
        "missing_metrics": missing_metrics,
        "reference_standards": REFERENCE_STANDARDS,
        "provider": "rule_engine_v1",
    }