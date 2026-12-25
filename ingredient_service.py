import re
from typing import Any, Dict, List

ALLERGEN_KEYWORDS = {
    "milk": ["milk", "whey", "casein", "lactose", "butter", "ghee", "skimmed milk powder", "milk solids"],
    "soy": ["soy", "soya", "soybean", "lecithin", "soy lecithin"],
    "wheat": ["wheat", "gluten", "barley", "rye", "maida", "semolina"],
    "sulphites": ["sulphite", "sulphites", "sulfite", "sulfites", "metabisulphite", "metabisulfite"],
    "tree_nuts": ["almond", "cashew", "walnut", "pistachio", "hazelnut", "pecan"],
    "peanuts": ["peanut", "groundnut"],
    "eggs": ["egg", "albumin"],
    "sesame": ["sesame", "til"],
    "fish_shellfish": ["fish", "shrimp", "prawn", "crab", "shellfish"],
}

FLAG_RULES = [
    ("partially_hydrogenated_oil", "Partially hydrogenated oils", [r"partially\s+hydrogenated"], "Industrial trans-fat risk; avoid where possible.", "Moderate-High"),
    ("hydrogenated_oil", "Hydrogenated oils", [r"\bhydrogenated\b"], "May indicate hardened oil or trans-fat carryover.", "Moderate"),
    ("added_sugar_sweetener", "Added sugars and sweeteners", [r"\bsugar\b", r"sucrose", r"glucose\s*syrup", r"high\s*fructose", r"corn\s*syrup", r"invert\s*sugar", r"dextrose", r"maltodextrin", r"aspartame", r"sucralose", r"acesulfame"], "Contributes free/added sugars or non-nutritive sweeteners.", "Moderate"),
    ("saturated_fat_source", "Saturated fat sources", [r"palm\s*oil", r"palmolein", r"coconut\s*oil", r"butter", r"ghee", r"palm\s*kernel"], "Concentrated source of saturated fatty acids.", "Moderate"),
    ("preservative", "Preservatives", [r"sodium\s*benzoate", r"potassium\s*sorbate", r"ins\s*2\d\d", r"e2\d\d", r"preservative"], "Extends shelf life; generally permitted within regulatory limits.", "Low"),
    ("emulsifier", "Emulsifiers", [r"lecithin", r"mono\s*and\s*diglycerides", r"polysorbate", r"ins\s*322", r"ins\s*471", r"emulsifier"], "Stabilizes oil/water phases; presence alone is not proof of harm.", "Low"),
    ("stabilizer", "Stabilizers", [r"xanthan\s*gum", r"guar\s*gum", r"carrageenan", r"pectin", r"stabilizer", r"ins\s*4\d\d"], "Controls texture/viscosity; evaluate in context of overall diet.", "Low"),
    ("artificial_colour", "Artificial colours", [r"tartrazine", r"sunset\s*yellow", r"allura\s*red", r"caramel\s+iv", r"artificial\s+colou?r", r"ins\s*1\d\d"], "Synthetic coloring agent; some consumers prefer to limit.", "Low-Moderate"),
    ("artificial_flavour", "Artificial flavours", [r"artificial\s+flavou?r", r"nature\s+identical\s+flavou?r"], "Added flavoring compound; check for regulatory compliance.", "Low"),
]


def _dedupe_preserve_order(items: List[str], max_items: int = 80) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for raw in items:
        cleaned = re.sub(r"\s+", " ", str(raw or "")).strip(" .;,\n\t")
        if not cleaned or len(cleaned) <= 1:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
        if len(deduped) >= max_items:
            break
    return deduped


def parse_ingredients_list(raw_text: str) -> List[str]:
    if not raw_text:
        return []
    match = re.search(r"ingredients?\s*[:\-]\s*(.+)", raw_text, flags=re.IGNORECASE | re.DOTALL)
    segment = match.group(1) if match else raw_text
    segment = re.split(
        r"(?:nutrition\s+information|allergen\s+information|allergen\s+advice|contains\s*:)",
        segment,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    parts = re.split(r",|;", segment)
    return _dedupe_preserve_order(parts)


def extract_allergens_from_text(text: str) -> List[str]:
    low = (text or "").lower()
    found = set()
    for allergen, keywords in ALLERGEN_KEYWORDS.items():
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in keywords):
            found.add(allergen)
    return sorted(found)


def analyze_ingredients(raw_ingredients: Any, raw_text: str = "") -> Dict[str, Any]:
    if isinstance(raw_ingredients, list):
        items = _dedupe_preserve_order([str(x) for x in raw_ingredients])
    else:
        items = parse_ingredients_list(str(raw_ingredients or raw_text or ""))

    flagged: List[Dict[str, str]] = []
    seen_flags = set()
    combined_source = " | ".join(items) + " " + (raw_text or "")
    allergens_set = set(extract_allergens_from_text(combined_source))
    processing_signals = set()

    for item in items:
        low = item.lower()
        for category, category_label, patterns, concern, severity in FLAG_RULES:
            if any(re.search(pat, low) for pat in patterns):
                flag_key = (low, category)
                if flag_key not in seen_flags:
                    seen_flags.add(flag_key)
                    flagged.append({
                        "ingredient": item,
                        "category": category_label,
                        "reason": f"Matched {category} indicator in ingredient text",
                        "concern": concern,
                        "severity_note": severity,
                    })
                if category in {
                    "partially_hydrogenated_oil",
                    "hydrogenated_oil",
                    "emulsifier",
                    "stabilizer",
                    "artificial_colour",
                    "artificial_flavour",
                    "preservative",
                }:
                    processing_signals.add(category)

    return {
        "ingredients": items,
        "allergens": sorted(allergens_set),
        "flagged_ingredients": flagged,
        "processing_indicators": {
            "signals": sorted(processing_signals),
            "ultra_processed_flag": any(
                k in processing_signals
                for k in {"partially_hydrogenated_oil", "hydrogenated_oil", "artificial_colour", "emulsifier"}
            ),
            "note": "Ingredient processing indicators are reported separately from nutritional quality and do not automatically prove health harm.",
        },
    }