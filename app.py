import time
import cv2
import easyocr
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
reader = easyocr.Reader(["en"], gpu=False)


@app.post("/scan")
def scan():
    start = time.perf_counter()

    file = request.files.get("image")
    if not file:
        return jsonify({"error": "image required"}), 400

    data = file.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return jsonify({"error": "invalid image"}), 400

    detections = reader.readtext(img, detail=1)
    text = " ".join(t for _, t, _ in detections)
    conf = round(sum(c for _, _, c in detections) / len(detections), 3) if detections else 0.0

    return jsonify({
        "text": text,
        "conf": conf,
        "time_taken_s": round(time.perf_counter() - start, 3),
        "file_size_kb": round(len(data) / 1024, 2),
    })


if __name__ == "__main__":
    app.run(port=5000, debug=True)