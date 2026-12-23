import cv2
import easyocr
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
reader = easyocr.Reader(["en"], gpu=False)

@app.post("/scan")
def scan():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "image required"}), 400

    arr = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return jsonify({"error": "invalid image"}), 400

    lines = reader.readtext(img, detail=0)
    return jsonify({"text": " ".join(lines)})

if __name__ == "__main__":
    app.run(port=5000, debug=True)