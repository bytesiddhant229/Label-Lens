from flask import Flask, jsonify, request
from ocr_service import run_ocr

app = Flask(__name__)


@app.post("/scan")
def scan():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "image required"}), 400

    try:
        result = run_ocr(file.read())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result)


if __name__ == "__main__":
    app.run(port=5000, debug=True)