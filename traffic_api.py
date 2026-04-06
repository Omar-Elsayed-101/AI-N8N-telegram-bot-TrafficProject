from flask import Flask, request, jsonify
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)

# --- Configuration ---
MODEL_PATH = "traffic_model.h5"
# This order must match exactly the order in train_model.py
CLASS_NAMES = ["Empty", "High", "Low", "Medium", "Traffic Jam"]
IMAGE_SIZE = 128

print(" Loading model...")
model = load_model(MODEL_PATH)
print(" Model ready!")

def preprocess_image(file_stream):
    file_bytes = np.frombuffer(file_stream.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image sent"}), 400
    
    try:
        file = request.files['image']
        processed_img = preprocess_image(file)
        
        predictions = model.predict(processed_img)
        
        print(f" Raw Predictions: {predictions}")
        
        class_idx = np.argmax(predictions)
        confidence = float(np.max(predictions))
        result_text = CLASS_NAMES[class_idx]
        
        return jsonify({
            "status": result_text,
            "confidence": round(confidence * 100, 2)
        })
        
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5005)
