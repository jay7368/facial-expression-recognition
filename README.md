# Facial Expression Recognition

Flask website that estimates 7 facial expressions with a CNN (deep learning) and a Haar cascade face detector.

## Run locally
    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5001

## Deploy on Render
1. Push this folder to a GitHub repository.
2. In Render: New > Blueprint > select the repository > Apply.

## Retrain
    pip install -r requirements-train.txt
    python train.py
    python convert.py emotion_model3.keras
