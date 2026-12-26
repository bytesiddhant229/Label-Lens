from __future__ import annotations

import json
import os
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from flask import Flask, jsonify, request

from reader import scan_label
from rules import FIELDS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
STORE = Path(os.getenv("TRACKER_PATH", "nutrition_log.json"))
LOCK = threading.Lock()


def _load_log_unlocked() -> Dict[str, Any]:
    if not STORE.exists():
        return {}
    return json.loads(STORE.read_text(encoding="utf-8"))


def _save_log_unlocked(data: Dict[str, Any]) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_name(f".{STORE.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, STORE)


def totals(day: str) -> Dict[str, Any]:
    with LOCK:
        entries = list(_load_log_unlocked().get(day, []))
    sums = {k: round(sum(float(e["nutrition"].get(k) or 0.0) for e in entries), 2) for k in FIELDS}
    return {"date": day, "entries_count": len(entries), "totals": sums, "entries": entries}


def log_food(result: Dict[str, Any], form: Any, default_label: str) -> Dict[str, Any]:
    nutrition = result["nutrition"]
    if form.get("grams"):
        grams = float(form["grams"])
        if grams <= 0:
            raise ValueError("grams must be positive")
        column, factor = nutrition["per_100"], grams / 100.0
    else:
        servings = float(form.get("servings") or 1)
        if servings <= 0:
            raise ValueError("servings must be positive")
        column, factor = nutrition["per_serving"], servings

    if all(v is None for v in column.values()):
        return {"error": "Not logged: missing nutrition values for selected basis."}

    day = date.fromisoformat(form.get("date") or date.today().isoformat()).isoformat()
    raw_label = form.get("label") or result["product"]["name"] or default_label
    entry = {
        "label": str(raw_label).strip(),
        "nutrition": {k: None if v is None else round(v * factor, 2) for k, v in column.items()},
    }
    with LOCK:
        data = _load_log_unlocked()
        data.setdefault(day, []).append(entry)
        _save_log_unlocked(data)
    return {"entry": entry, **totals(day)}


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/scan")
def scan():
    files = request.files.getlist("image")
    if not 1 <= len(files) <= 4:
        return jsonify({"error": "Send 1 to 4 'image' files."}), 400
    payloads = [f.read() for f in files]
    if any(not b for b in payloads):
        return jsonify({"error": "One or more uploaded images are empty."}), 400

    start = time.perf_counter()
    try:
        result = scan_label(payloads)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("scan failed")
        return jsonify({"error": f"Label analysis failed: {exc}"}), 502

    if request.values.get("track", "").lower() in {"1", "true", "yes"}:
        try:
            result["tracker"] = log_food(result, request.values, files[0].filename or "Scanned item")
        except ValueError as exc:
            result["tracker"] = {"error": f"Not logged: {exc}"}

    result["time_taken_s"] = round(time.perf_counter() - start, 2)
    return jsonify(result)


@app.get("/tracker")
def tracker():
    day_param = request.args.get("date") or date.today().isoformat()
    try:
        day = date.fromisoformat(day_param).isoformat()
    except ValueError:
        return jsonify({"error": "Invalid date. Use YYYY-MM-DD."}), 400
    return jsonify(totals(day))


@app.delete("/tracker")
def clear_tracker():
    day_param = request.args.get("date")
    with LOCK:
        data = _load_log_unlocked()
        if day_param:
            try:
                day = date.fromisoformat(day_param).isoformat()
            except ValueError:
                return jsonify({"error": "Invalid date. Use YYYY-MM-DD."}), 400
            data.pop(day, None)
        else:
            data.clear()
        _save_log_unlocked(data)
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)