import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils import class_weight


IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20

CLASS_NAMES = ["Empty", "High", "Low", "Medium", "Traffic Jam"]

def load_data_from_folder(folder_path):
    images = []
    labels = []
    print(f"\n Reading data from: {folder_path}")
    
    
    if not os.path.exists(folder_path):
        print(f" Error: Folder not found {folder_path}")
        return np.array([]), np.array([])

    counts = {name: 0 for name in CLASS_NAMES}
    
    for label_index, class_name in enumerate(CLASS_NAMES):
        class_path = os.path.join(folder_path, class_name)
        
        if not os.path.exists(class_path):
            print(f" Warning: Class folder '{class_name}' not found in {folder_path}")
            continue
            
        # Read images
        for img_name in os.listdir(class_path):
            try:
                img_path = os.path.join(class_path, img_name)
                img = cv2.imread(img_path)
                if img is None: continue
                
                # Image processing
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
                
                images.append(img)
                labels.append(label_index)
                counts[class_name] += 1
            except Exception as e:
                pass
    
    print(" Statistics:")
    for name, count in counts.items():
        print(f"   - {name}: {count}")
        
    return np.array(images), np.array(labels)


print("--- Loading Training Data ---")
X_train, y_train = load_data_from_folder(os.path.join("dataset", "training"))

print("--- Loading Validation Data ---")
X_val, y_val = load_data_from_folder(os.path.join("dataset", "validation"))

if len(X_train) == 0:
    print(" Stop: No training data found!")
    exit()

X_train = X_train / 255.0
if len(X_val) > 0:
    X_val = X_val / 255.0

try:
    class_weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    weights_dict = dict(enumerate(class_weights))
    print(f"\n Class Weights: {weights_dict}")
except:
    weights_dict = None
    print("\n Class weights not calculated (data might be balanced or too small)")

data_gen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(5, activation='softmax') 
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

print("\n Starting Training...")
history = model.fit(
    data_gen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_val, y_val) if len(X_val) > 0 else None,
    class_weight=weights_dict
)

model.save("traffic_model.h5")
print("\n Saved: traffic_model.h5")
