import os
import numpy as np
try:
    import tensorflow as tf
    from tensorflow import keras
    print("TensorFlow and Keras imported successfully.")
except ImportError as e:
    print("Error: Failed to import TensorFlow/Keras.", e)
    exit()

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "converted_keras", "keras_model.h5")
labels_path = os.path.join(base_dir, "converted_keras", "labels.txt")

try:
    model = keras.models.load_model(model_path)
    print("Model loaded successfully.")
    print("Model input shape:", model.input_shape)
except Exception as e:
    print(f"Error: Failed to load model. {e}")

try:
    with open(labels_path, 'r') as file:
        labels = [line.split()[1] for line in file.read().splitlines()]
    print("Labels loaded:", labels)
except Exception as e:
    print(f"Error: Failed to load labels. {e}")

# Test prediction with dummy data
dummy_input = np.random.rand(1, 224, 224, 3)
try:
    prediction = model.predict(dummy_input, verbose=0)
    print("Prediction shape:", prediction.shape)
    print("Prediction:", prediction)
    index = np.argmax(prediction)
    print("Predicted index:", index)
    print("Predicted label:", labels[index] if index < len(labels) else "Unknown")
except Exception as e:
    print("Error during prediction:", e)
