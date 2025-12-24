import numpy as np
import tensorflow as tf
from keras import layers, models
from emnist import extract_training_samples, extract_test_samples
from .segmentation import segment_characters, display_segments
import os
import gzip
import idx2numpy

def get_emnist_dataset():
    images_path = '../emnist/emnist-balanced-train-images-idx3-ubyte.gz'
    labels_path = '../emnist/emnist-balanced-train-labels-idx1-ubyte.gz'
    
    print("Loading local dataset...")
    with gzip.open(images_path, 'rb') as f:
        x_train = idx2numpy.convert_from_file(f)
    with gzip.open(labels_path, 'rb') as f:
        y_train = idx2numpy.convert_from_file(f)
    
    return x_train, y_train

def train_emnist_model():
    # balanced set -> 47 classes: 0-9, A-Z, some lowercase
    x_train, y_train = get_emnist_dataset()

    # Normalize and Reshape
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    num_classes = 47

    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("Training model...")
    model.fit(x_train, y_train, epochs=10, batch_size=128, validation_split=0.1)
    
    model.save('emnist_model.keras')
    return model

def predict_text(final_image, model):
    print("Predicting text...")
    EMNIST_MAP = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

    def get_label(index):
        return EMNIST_MAP[index]
    
    chars = segment_characters(final_image) 
    # display_segments(chars)
    
    detected_text = []

    for c in chars:
        # Prepare for CNN (1, 28, 28, 1)
        img_input = c.reshape(1, 28, 28, 1) / 255.0
        
        prediction = model.predict(img_input, verbose=0)
        label_idx = np.argmax(prediction)
        detected_text.append(get_label(label_idx))
    
    return "".join(detected_text)

def load_cnn_model(model_path):
    if os.path.exists(model_path):
        model = tf.keras.models.load_model(model_path)
        print("Model loaded successfully!")
        return model
    else:
        print(f"Error: Model file not found at {model_path}")
        return None