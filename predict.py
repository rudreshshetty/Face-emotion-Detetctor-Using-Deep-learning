import json
import os
from collections import Counter, deque

import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_PATHS = [
    os.path.join(BASE_DIR, 'models', 'emotion_model_best.h5'),
    os.path.join(BASE_DIR, 'models', 'emotion_model.h5')
]
CLASS_INDICES_PATH = os.path.join(BASE_DIR, 'models', 'class_indices.json')

DEFAULT_EMOTION_LABELS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
IMAGE_SIZE = (96, 96)
CONFIDENCE_THRESHOLD = 0.30
APPLY_CLAHE = True
SMOOTHING_WINDOW = 10

class EmotionPredictor:
    """Predict emotions from facial images using a pre-trained model."""
    
    def __init__(self, model_path=None):
        """Initialize the predictor by loading the trained model."""
        self.model = None
        self.model_path = model_path
        self.emotions = DEFAULT_EMOTION_LABELS
        self.recent_emotions = deque(maxlen=SMOOTHING_WINDOW)
        self.recent_probabilities = deque(maxlen=SMOOTHING_WINDOW)
        self.previous_emotion = None
        self.load_class_mapping()
        self.load_model()
    
    def find_model_path(self):
        for path in MODEL_PATHS:
            if os.path.exists(path):
                return path
        return None

    def load_class_mapping(self):
        """Load the class index mapping saved during training."""
        if os.path.exists(CLASS_INDICES_PATH):
            try:
                with open(CLASS_INDICES_PATH, 'r') as file:
                    class_indices = json.load(file)
                ordered = sorted(class_indices.items(), key=lambda x: x[1])
                self.emotions = [label for label, _ in ordered]
                print(f'Loaded class mapping: {self.emotions}')
            except Exception as exc:
                print(f'Could not load class mapping: {exc}')
                self.emotions = DEFAULT_EMOTION_LABELS
        else:
            self.emotions = DEFAULT_EMOTION_LABELS

    def load_model(self):
        """Load the pre-trained emotion model."""
        self.model_path = self.find_model_path()
        if self.model_path is None:
            print('No saved emotion model found. Train the model first using train.py')
            self.model = None
            return

        try:
            self.model = load_model(self.model_path)
            self.input_shape = self.model.input_shape
            self.expected_channels = self.input_shape[-1] if self.input_shape is not None else 1
            self.input_height = int(self.input_shape[1] or 48)
            self.input_width = int(self.input_shape[2] or 48)
            self.is_grayscale = self.expected_channels == 1
            print(f'Emotion model loaded from {self.model_path}')
            print(f'Expected input shape: {self.input_shape}, grayscale={self.is_grayscale}')
        except Exception as exc:
            print(f'Error loading model: {exc}')
            self.model = None
            self.input_shape = None
            self.expected_channels = 1
            self.input_height = 48
            self.input_width = 48
            self.is_grayscale = True

    def preprocess_face(self, face_roi):
        """Preprocess a face region for prediction."""
        if face_roi is None or face_roi.size == 0:
            return None

        face = face_roi.copy()
        if len(face.shape) == 2 or face.shape[2] == 1:
            if not self.is_grayscale:
                face = cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
        else:
            if self.is_grayscale:
                face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
        # Apply CLAHE/contrast enhancement to improve mouth/teeth visibility
        try:
            if APPLY_CLAHE:
                if self.is_grayscale:
                    face_eq = cv2.equalizeHist(face)
                    face = face_eq
                else:
                    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
                    l, a, b = cv2.split(lab)
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    cl = clahe.apply(l)
                    limg = cv2.merge((cl, a, b))
                    face = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        except Exception:
            pass

        if self.is_grayscale:
            face_resized = cv2.resize(face, (self.input_width, self.input_height))
            face_resized = face_resized.astype('uint8')
            face_equalized = cv2.equalizeHist(face_resized)
            face_normalized = face_equalized.astype('float32') / 255.0
            face_expanded = np.expand_dims(face_normalized, axis=(0, -1))
        else:
            face_resized = cv2.resize(face, (self.input_width, self.input_height))
            face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
            face_float = face_rgb.astype('float32')
            face_preprocessed = preprocess_input(face_float)
            face_expanded = np.expand_dims(face_preprocessed, axis=0)

        return face_expanded

    def predict_ensemble(self, face_rois):
        """Predict by averaging model probabilities from multiple face crops."""
        if self.model is None or not face_rois:
            return None, None, {}

        preprocessed_list = []
        for roi in face_rois:
            p = self.preprocess_face(roi)
            if p is not None:
                preprocessed_list.append(p)

        if len(preprocessed_list) == 0:
            return None, None, {}

        try:
            # Stack along batch dim
            stack = np.vstack(preprocessed_list)
            preds = self.model.predict(stack, verbose=0)
            preds = np.clip(preds, 1e-7, 1.0)
            preds = preds / np.sum(preds, axis=1, keepdims=True)
            averaged = np.mean(preds, axis=0)
            averaged = averaged / np.sum(averaged)

            emotion_idx = int(np.argmax(averaged))
            confidence = float(averaged[emotion_idx])
            probabilities = {self.emotions[i]: float(averaged[i]) for i in range(len(self.emotions))}
            emotion = self.emotions[emotion_idx]
            if confidence < CONFIDENCE_THRESHOLD:
                emotion = 'Uncertain'
            else:
                emotion = self.smooth_prediction(emotion)
            # update smoothing buffers
            self.recent_probabilities.append(averaged)
            return emotion, confidence, probabilities
        except Exception as exc:
            print(f'Ensemble prediction error: {exc}')
            return None, None, {}
    
    def predict(self, face_roi):
        """Predict the most likely emotion and return confidence."""
        emotion, confidence, _ = self.predict_with_probabilities(face_roi)
        return emotion, confidence

    def predict_with_probabilities(self, face_roi):
        """Predict emotion and return all class probabilities."""
        if self.model is None:
            return None, None, {}
        
        preprocessed = self.preprocess_face(face_roi)
        if preprocessed is None:
            return None, None, {}
        
        try:
            predictions = self.model.predict(preprocessed, verbose=0)[0]
            predictions = np.clip(predictions, 1e-7, 1.0)
            predictions = predictions / np.sum(predictions)
            self.recent_probabilities.append(predictions)
            averaged = np.mean(np.stack(self.recent_probabilities), axis=0)
            averaged = averaged / np.sum(averaged)

            emotion_idx = int(np.argmax(averaged))
            confidence = float(averaged[emotion_idx])
            probabilities = {self.emotions[i]: float(averaged[i]) for i in range(len(self.emotions))}
            emotion = self.emotions[emotion_idx]
            if confidence < CONFIDENCE_THRESHOLD:
                emotion = 'Uncertain'
            else:
                emotion = self.smooth_prediction(emotion)
            return emotion, confidence, probabilities
        except Exception as exc:
            print(f'Prediction error: {exc}')
            return None, None, {}

    def get_top_predictions(self, probabilities, top_n=3):
        """Return the top N predictions sorted by probability."""
        sorted_items = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        return [(label, float(score)) for label, score in sorted_items[:top_n]]

    def reset_smoothing(self):
        """Reset temporal smoothing state when the face is lost or the stream is restarted."""
        self.recent_probabilities.clear()
        self.recent_emotions.clear()
        self.previous_emotion = None

    def smooth_prediction(self, emotion):
        """Apply temporal smoothing to avoid rapid emotion changes."""
        if emotion is None:
            return self.previous_emotion
        self.recent_emotions.append(emotion)
        most_common, count = Counter(self.recent_emotions).most_common(1)[0]
        if count >= max(2, (len(self.recent_emotions) // 2) + 1):
            self.previous_emotion = most_common
        return self.previous_emotion or emotion
