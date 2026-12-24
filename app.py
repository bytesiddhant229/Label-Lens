from dotenv import load_dotenv
from flask import Flask, jsonify, request
from health_service import evaluate_ocr_with_llm
from tracker_service import get_totals, log_entry
from vlm_service import analyze_label_image

load_dotenv()
app = Flask(__name__)


def _flag(name: str) -> bool:
    raw = request.form.get(name, request.args.get(name))
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes"}


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/scan")
def scan():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "image required"}), 400

    show_nutrition = _flag("nutrition")
    check_healthy = _flag("healthy")
    track = _flag("track")  # Strictly opt-in; never logs unless explicitly true

    try:
        analysis = analyze_label_image(file.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"VLM analysis failed: {exc}"}), 502

    result = {
        "text": analysis["text"],
        "time_taken_s": analysis["time_taken_s"],
        "file_size_kb": analysis["file_size_kb"],
    }

    if show_nutrition:
        result["nutrition"] = analysis["nutrition"]
    if check_healthy:
        result["health_check"] = analysis["health_check"]
    if track:
        label = request.form.get("label", file.filename or "Scanned item")
        day = request.form.get("date")
        result["tracker"] = log_entry(label, analysis["nutrition"], day=day)

    return jsonify(result)


@app.post("/track")
def track_item():
    payload = request.get_json(silent=True) or {}
    label = payload.get("label") or request.form.get("label") or "Tracked item"
    day = payload.get("date") or request.form.get("date")
    nutrition = payload.get("nutrition")

    if not isinstance(nutrition, dict):
        text = payload.get("text") or request.form.get("text", "")
        if not text:
            return jsonify({"error": "provide nutrition object or text to track"}), 400
        nutrition = evaluate_ocr_with_llm(text)["nutrition"]

    return jsonify(log_entry(label, nutrition, day=day)), 201


@app.get("/tracker")
def tracker():
    return jsonify(get_totals(request.args.get("date")))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)