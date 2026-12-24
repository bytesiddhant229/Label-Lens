import re

PATTERNS = {
    "calories_kcal": r"(?:energy|calories?)[^0-9]{0,20}(\d+(?:\.\d+)?)\s*(?:kcal|cal)?",
    "protein_g": r"protein[^0-9]{0,15}(\d+(?:\.\d+)?)\s*g",
    "carbs_g": r"(?:carbohydrate|carbs?)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*g",
    "fat_g": r"(?:total\s+fat|fat)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*g",
    "fiber_g": r"(?:dietary\s+)?fib(?:er|re)[^0-9]{0,15}(\d+(?:\.\d+)?)\s*g",
    "sugar_g": r"(?:total\s+)?sugars?[^0-9]{0,15}(\d+(?:\.\d+)?)\s*g",
    "sodium_mg": r"sodium[^0-9]{0,15}(\d+(?:\.\d+)?)\s*(?:mg|g)?",
}


def parse_nutrition(text: str) -> dict:
    low = re.sub(r"\s+", " ", text.lower())
    parsed = {}

    for key, pattern in PATTERNS.items():
        match = re.search(pattern, low)
        if not match:
            parsed[key] = None
            continue
        val = float(match.group(1))
        if (
            key == "sodium_mg"
            and re.search(rf"{re.escape(match.group(0))}\s*g\b", low)
            and "mg" not in match.group(0)
        ):
            val *= 1000
        parsed[key] = round(val, 2)

    return parsed