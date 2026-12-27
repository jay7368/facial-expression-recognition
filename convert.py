"""Convert a Keras CNN to the lightweight format used on the server."""
import sys

import tensorflow as tf

source = sys.argv[1] if len(sys.argv) > 1 else "emotion_model2.keras"
model = tf.keras.models.load_model(source)
data = tf.lite.TFLiteConverter.from_keras_model(model).convert()
with open("emotion_model.tflite", "wb") as f:
    f.write(data)
print("Saved emotion_model.tflite")
