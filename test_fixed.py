import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import os
import time

# Try importing TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    print("[OK] TensorFlow and Keras imported successfully.")
except ImportError as e:
    print("[ERROR] Failed to import TensorFlow/Keras.", e)
    exit()

# ---------------- Webcam Setup ----------------
def init_webcam():
    
    for i in range(5):  # Try indices 0–4
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # Use CAP_V4L2 on Linux
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            print(f"[OK] Webcam opened successfully at index {i}")
            time.sleep(2)  # Allow initialization
            return cap
        cap.release()
    print("[ERROR] Cannot access any webcam. Check permissions or connection.")
    exit()

# ---------------- Hand Detector ----------------
try:
    detector = HandDetector(maxHands=1)
    print("[OK] HandDetector initialized successfully.")
except RuntimeError as e:
    print("[ERROR] Failed to initialize HandDetector.", e)
    exit()

offset = 20
imgSize = 224  # Changed to 224 to match model input

# ---------------- Paths ----------------
base_dir = os.path.dirname(os.path.abspath(__file__))
print(f"Base directory: {base_dir}")

model_path = os.path.join(base_dir, "converted_keras", "keras_model.h5")
labels_path = os.path.join(base_dir, "converted_keras", "labels.txt")

print(f"Model path: {model_path}")
print(f"Labels path: {labels_path}")

# ---------------- Load Model ----------------
try:
    model = keras.models.load_model(model_path)
    print("[OK] Model loaded successfully.")
except Exception as e:
    print(f"[ERROR] Failed to load model. {e}")
    exit()

# ---------------- Load Labels ----------------
try:
    with open(labels_path, 'r') as file:
        labels = [line.split()[1] for line in file.read().splitlines()]
    print("[OK] Labels loaded:", labels)
except Exception as e:
    print(f"[ERROR] Failed to load labels. {e}")
    exit()

print("[START] Starting gesture prediction. Press 'q' to quit.")

# Initialize webcam
cap = init_webcam()

# ---------------- Main Loop ----------------
while True:
    success, img = cap.read()
    if not success:
        print("[ERROR] Failed to read from webcam. Exiting...")
        break

    imgOutput = img.copy()
    hands, _ = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Ensure cropping coordinates are within image bounds
        y1 = max(0, y - offset)
        y2 = min(img.shape[0], y + h + offset)
        x1 = max(0, x - offset)
        x2 = min(img.shape[1], x + w + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size == 0:
            continue

        aspectRatio = h / w
        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wCal + wGap] = imgResize
        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hCal + hGap, :] = imgResize
            
        # Normalize + reshape for model
        imgWhite = imgWhite / 255.0
        imgWhite = np.expand_dims(imgWhite, axis=0)

        try:
            prediction = model.predict(imgWhite, verbose=0)
            index = np.argmax(prediction)
            confidence = prediction[0][index]

            label = labels[index] if 0 <= index < len(labels) and confidence > 0.3 else "Unknown"  # Lowered threshold
            cv2.putText(imgOutput, f"{label} ({confidence:.2f})", (x, y - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        except Exception as e:
            print("[ERROR] during prediction:", e)

        cv2.imshow('ImageCrop', imgCrop)
        cv2.imshow('ImageWhite', (imgWhite[0] * 255).astype(np.uint8))

    cv2.imshow('Image', imgOutput)

    key = cv2.waitKey(1)
    if key == ord("q"):
        break

# ---------------- Cleanup ----------------
cap.release()
cv2.destroyAllWindows()
print("[STOP] Gesture prediction ended.")
