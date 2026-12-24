try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = lambda *a, **kw: None
from flask import Flask, jsonify, request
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
    track = _flag("track")

    try:
        analysis = analyze_label_image(file.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"VLM analysis failed: {exc}"}), 502

    result = {
        "product": analysis["product"],
        "ingredients": analysis["ingredients"],
        "flagged_ingredients": analysis["flagged_ingredients"],
        "processing_indicators": analysis["processing_indicators"],
        "allergens": analysis["allergens"],
        "confidence": analysis["confidence"],
        "missing_information": analysis["missing_information"],
        "ocr_text": analysis["ocr_text"],
        "text": analysis["text"],
        "time_taken_s": analysis["time_taken_s"],
        "file_size_kb": analysis["file_size_kb"],
        "cached": analysis.get("cached", False),
    }

    if show_nutrition:
        result["nutrition"] = analysis["nutrition"]
    if check_healthy:
        result["health_assessment"] = analysis["health_assessment"]
        result["health_check"] = {
            "healthy": analysis["health_assessment"]["healthy"],
            "score": analysis["health_assessment"]["score"],
            "classification": analysis["health_assessment"]["classification"],
            "summary": analysis["health_assessment"]["explanation"],
            "provider": analysis["health_assessment"]["provider"],
        }
    if track:
        label = request.form.get("label", file.filename or "Scanned item")
        day = request.form.get("date")
        nut_to_log = analysis["nutrition"]["per_serving"] or analysis["nutrition"]["per_100g"]
        result["tracker"] = log_entry(label, nut_to_log, day=day)

    return jsonify(result)


@app.get("/tracker")
def tracker():
    return jsonify(get_totals(request.args.get("date")))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)