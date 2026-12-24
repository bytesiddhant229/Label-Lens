import json
from datetime import date
from pathlib import Path

STORE_PATH = Path("nutrition_log.json")
FIELDS = [
    "calories_kcal",
    "protein_g",
    "carbs_g",
    "fat_g",
    "fiber_g",
    "sugar_g",
    "sodium_mg",
]


def _load() -> dict:
    if not STORE_PATH.exists():
        return {}
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def _save(data: dict) -> None:
    STORE_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def log_entry(label: str, nutrition: dict, day: str | None = None) -> dict:
    day_key = day or date.today().isoformat()
    data = _load()
    data.setdefault(day_key, [])

    entry = {"label": label or "Scanned item", "nutrition": nutrition}
    data[day_key].append(entry)
    _save(data)
    return {"date": day_key, "entry": entry, "totals": get_totals(day_key)}


def get_totals(day: str | None = None) -> dict:
    day_key = day or date.today().isoformat()
    entries = _load().get(day_key, [])
    totals = {k: 0.0 for k in FIELDS}

    for item in entries:
        nut = item.get("nutrition", {})
        for k in FIELDS:
            if isinstance(nut.get(k), (int, float)) and not isinstance(nut.get(k), bool):
                totals[k] = round(totals[k] + nut[k], 2)

    return {
        "date": day_key,
        "entries_count": len(entries),
        "totals": totals,
        "entries": entries,
    }