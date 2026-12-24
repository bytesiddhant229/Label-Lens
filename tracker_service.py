import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, Optional

STORE_PATH = Path("nutrition_log.json")
FIELDS = [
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


def _load(store_path: Path = STORE_PATH) -> Dict[str, Any]:
    if not store_path.exists():
        return {}
    return json.loads(store_path.read_text(encoding="utf-8"))


def _save(data: Dict[str, Any], store_path: Path = STORE_PATH) -> None:
    store_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def log_entry(label: str, nutrition: Dict[str, Any], day: Optional[str] = None, store_path: Path = STORE_PATH) -> Dict[str, Any]:
    day_key = day or date.today().isoformat()
    data = _load(store_path)
    data.setdefault(day_key, [])

    entry = {"label": label or "Scanned item", "nutrition": nutrition}
    data[day_key].append(entry)
    _save(data, store_path)
    return {"date": day_key, "entry": entry, "totals": get_totals(day_key, store_path)}


def get_totals(day: Optional[str] = None, store_path: Path = STORE_PATH) -> Dict[str, Any]:
    day_key = day or date.today().isoformat()
    entries = _load(store_path).get(day_key, [])
    totals = {k: 0.0 for k in FIELDS}

    for item in entries:
        nut = item.get("nutrition", {})
        source = nut.get("per_serving") if isinstance(nut.get("per_serving"), dict) and nut.get("per_serving") else nut
        for k in FIELDS:
            val = source.get(k)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                totals[k] = round(totals[k] + float(val), 3)

    return {
        "date": day_key,
        "entries_count": len(entries),
        "totals": totals,
        "entries": entries,
    }