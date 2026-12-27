"""Retrain the model. Saves emotion_model3.keras, so your current models stay safe."""
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_gen = ImageDataGenerator(rescale=1/255, validation_split=0.2, rotation_range=10,
                               width_shift_range=0.1, height_shift_range=0.1,
                               zoom_range=0.1, horizontal_flip=True)
val_gen = ImageDataGenerator(rescale=1/255, validation_split=0.2)
opts = dict(target_size=(48, 48), color_mode="grayscale", batch_size=64, class_mode="categorical")
train = train_gen.flow_from_directory("archive/train", subset="training", **opts)
val = val_gen.flow_from_directory("archive/train", subset="validation", shuffle=False, **opts)
test = ImageDataGenerator(rescale=1/255).flow_from_directory("archive/test", shuffle=False, **opts)

# Softened class weights so the rare "disgust" class is not ignored
weights = np.sqrt(compute_class_weight("balanced", classes=np.arange(7), y=train.classes))

model = tf.keras.Sequential([tf.keras.Input((48, 48, 1))])
for filters in (64, 128, 256):
    for _ in range(2):
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.ReLU())
    model.add(layers.MaxPooling2D())
    model.add(layers.Dropout(0.25))
for layer in (layers.GlobalAveragePooling2D(), layers.Dense(256, activation="relu"),
              layers.Dropout(0.4), layers.Dense(7, activation="softmax")):
    model.add(layer)

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=80, class_weight=dict(enumerate(weights)),
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=12, restore_best_weights=True),
                     tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4)])
model.save("emotion_model3.keras")
with open("class_names.json", "w") as f:
    json.dump(list(train.class_indices), f)
print(classification_report(test.classes, model.predict(test).argmax(1),
                            target_names=list(test.class_indices), zero_division=0))
