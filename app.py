import json
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

# Deep learning: the trained CNN in LiteRT format
model = Interpreter(model_path=str(BASE / "emotion_model.tflite"))
model.allocate_tensors()
input_index = model.get_input_details()[0]["index"]
output_index = model.get_output_details()[0]["index"]
lock = Lock()  # the interpreter is not thread-safe
class_names = json.loads((BASE / "class_names.json").read_text())
# Classical machine learning: Haar cascade face detector
cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def classify(face):
    with lock:
        model.set_tensor(input_index, face[None, ..., None])
        model.invoke()
        return model.get_tensor(output_index)[0]


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    file = request.files.get("image")
    data = np.frombuffer(file.read(), np.uint8) if file else np.array([], np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        return jsonify(error="Choose a JPG or PNG image."), 400

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    faces = []
    for x, y, w, h in boxes:
        face = cv2.resize(gray[y:y+h, x:x+w], (48, 48)).astype("float32") / 255.0
        faces.append({
            "box": [int(x), int(y), int(w), int(h)],
            "scores": {n: float(p) for n, p in zip(class_names, classify(face))},
        })
    height, width = gray.shape
    return jsonify(width=width, height=height, faces=faces)


if __name__ == "__main__":
    app.run(port=5001, debug=False)
