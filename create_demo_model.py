"""
Create a demo emotion detection model using synthetic training data.
This allows you to test the emotion detection pipeline immediately.
Later, replace with a model trained on real FER2013 data.
"""

import os
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, LSTM, Dense, Flatten, Dropout, BatchNormalization, Reshape
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import warnings
warnings.filterwarnings('ignore')

# Configuration
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'emotion_model.h5')

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
IMAGE_SIZE = (48, 48)
SAMPLES_PER_EMOTION = 100  # Small dataset for demo

os.makedirs(MODEL_DIR, exist_ok=True)


def generate_synthetic_face(emotion_idx):
    """Generate a synthetic grayscale face image with emotion characteristics."""
    image = np.ones((48, 48), dtype=np.uint8) * 128
    
    # Add basic face structure (circles/shapes representing facial features)
    cv2.circle(image, (24, 20), 8, 100, -1)      # Left eye
    cv2.circle(image, (36, 20), 8, 100, -1)      # Right eye
    cv2.circle(image, (30, 32), 3, 0, -1)         # Nose
    
    # Add emotion-specific mouth patterns
    if emotion_idx == 0:  # Angry - downward mouth
        cv2.polylines(image, [np.array([(18, 38), (24, 42), (30, 38)])], False, 0, 2)
        cv2.line(image, (18, 38), (30, 38), 0, 2)
    elif emotion_idx == 1:  # Disgust - twisted mouth
        cv2.line(image, (18, 40), (42, 38), 0, 2)
    elif emotion_idx == 2:  # Fear - wide open mouth
        cv2.rectangle(image, (22, 36), (38, 44), 0, 2)
    elif emotion_idx == 3:  # Happy - upward smile
        cv2.ellipse(image, (30, 40), (12, 6), 0, 0, 180, 0, 2)
    elif emotion_idx == 4:  # Sad - downward mouth
        cv2.ellipse(image, (30, 40), (12, 6), 0, 180, 360, 0, 2)
    elif emotion_idx == 5:  # Surprise - O-shaped mouth
        cv2.circle(image, (30, 40), 5, 0, 2)
    else:  # Neutral - straight mouth
        cv2.line(image, (18, 40), (42, 40), 0, 2)
    
    # Add some noise for variation
    noise = np.random.normal(0, 5, image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    
    return image


def create_synthetic_dataset():
    """Create synthetic training dataset for all emotions."""
    print("📊 Creating synthetic emotion dataset...")
    
    for emotion_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = os.path.join(TRAIN_DIR, emotion)
        os.makedirs(emotion_dir, exist_ok=True)
        
        print(f"  Generating {SAMPLES_PER_EMOTION} images for {emotion}...", end=' ')
        for i in range(SAMPLES_PER_EMOTION):
            image = generate_synthetic_face(emotion_idx)
            # Add emotion-specific variations
            if i % 3 == 0:
                image = cv2.GaussianBlur(image, (3, 3), 0)
            elif i % 3 == 1:
                image = cv2.addWeighted(image, 0.9, np.full_like(image, 100), 0.1, 0)
            
            # Save image
            filename = os.path.join(emotion_dir, f'{emotion}_{i:04d}.jpg')
            cv2.imwrite(filename, image)
        print("✓")
    
    print("✅ Dataset created successfully!\n")


def build_emotion_model():
    """Build CNN+LSTM emotion detection model."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Conv2D(128, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        
        Flatten(),
        Reshape((1, -1)),
        LSTM(128, activation='relu'),
        Dropout(0.4),
        
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(7, activation='softmax')  # 7 emotion classes
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model


def train_model():
    """Train the emotion detection model on synthetic data."""
    print("🧠 Building and training emotion detection model...\n")
    
    # Create model
    model = build_emotion_model()
    print("Model Summary:")
    model.summary()
    print()
    
    # Data augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2]
    )
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        color_mode='grayscale',
        class_mode='categorical',
        batch_size=32,
        shuffle=True
    )
    
    # Callbacks
    callbacks = [
        EarlyStopping(monitor='loss', patience=3, verbose=1, restore_best_weights=True),
        ModelCheckpoint(MODEL_PATH, monitor='loss', save_best_only=True, verbose=1)
    ]
    
    # Train
    print("🚀 Training on synthetic data (5 epochs)...\n")
    history = model.fit(
        train_generator,
        epochs=5,
        steps_per_epoch=7,  # 7 emotions
        callbacks=callbacks,
        verbose=1
    )
    
    # Save model
    model.save(MODEL_PATH)
    print(f"\n✅ Model saved to {MODEL_PATH}")
    print(f"\n📊 Training complete!")
    print(f"   Final Loss: {history.history['loss'][-1]:.4f}")
    print(f"   Final Accuracy: {history.history['accuracy'][-1]:.4f}")
    
    return model


def main():
    """Main function to create dataset and train model."""
    print("=" * 60)
    print("  EMOTION DETECTION MODEL - DEMO VERSION")
    print("=" * 60)
    print()
    
    # Step 1: Create synthetic dataset
    create_synthetic_dataset()
    
    # Step 2: Train model
    train_model()
    
    print()
    print("=" * 60)
    print("✨ READY TO USE!")
    print("=" * 60)
    print()
    print("The emotion detection model is now ready!")
    print()
    print("📷 Next steps:")
    print("   1. Restart the Flask app (it will auto-load the model)")
    print("   2. Open webcam in the app")
    print("   3. Click 'Start Camera' to see emotion detection")
    print()
    print("📝 NOTE: This is a DEMO model trained on synthetic data.")
    print("   For production, train with real FER2013 dataset.")
    print()


if __name__ == '__main__':
    main()
