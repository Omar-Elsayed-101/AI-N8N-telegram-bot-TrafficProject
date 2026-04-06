import cv2
import numpy as np
import tensorflow as tf

# CONFIG
MODEL_PATH = "traffic_model.h5"
TEST_IMAGE = "dataset/testing/Low/0a10067e-8b02-4dfe-bfaf-0c5ec5e66d3c.jpg" # <--- Pick a REAL heavy image from your folder
CLASS_NAMES = ["Empty", "High", "Low", "Medium", "Traffic Jam"] # Make sure this order matches your folders!

# Load
model = tf.keras.models.load_model(MODEL_PATH)

# Process
img = cv2.imread(TEST_IMAGE)
if img is None:
    print("Error: Image not found!")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Ensure this matches training
img = cv2.resize(img, (128, 128))
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Predict
preds = model.predict(img)
print(f"Raw Probabilities: {preds}")
print(f"Result: {CLASS_NAMES[np.argmax(preds)]}")