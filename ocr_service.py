import time
import cv2
import easyocr
import numpy as np

reader = easyocr.Reader(["en"], gpu=False)


def run_ocr(image_bytes: bytes) -> dict:
    start = time.perf_counter()

    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("invalid image")

    detections = reader.readtext(img, detail=1)
    text = " ".join(t for _, t, _ in detections)
    conf = round(sum(c for _, _, c in detections) / len(detections), 3) if detections else 0.0

    return {
        "text": text,
        "conf": conf,
        "time_taken_s": round(time.perf_counter() - start, 3),
        "file_size_kb": round(len(image_bytes) / 1024, 2),
    }