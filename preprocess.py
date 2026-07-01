import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

EMOTION_LABELS = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Sad',
    5: 'Surprise',
    6: 'Neutral'
}

TARGET_SIZE = (48, 48)
EMOTIONS = list(EMOTION_LABELS.values())


def create_dataset_directories(base_dir: str) -> None:
    """Create the train/validation/test directories with emotion subfolders."""
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(base_dir, subset)
        os.makedirs(subset_dir, exist_ok=True)
        for emotion in EMOTIONS:
            os.makedirs(os.path.join(subset_dir, emotion), exist_ok=True)


def load_fer2013(csv_path: str) -> pd.DataFrame:
    """Load the FER2013 CSV dataset into a pandas DataFrame."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f'FER2013 CSV file not found at {csv_path}')

    data = pd.read_csv(csv_path)
    required_columns = {'emotion', 'pixels', 'Usage'}
    if not required_columns.issubset(set(data.columns)):
        raise ValueError('FER2013 CSV does not contain required columns: emotion, pixels, Usage')
    return data


def pixels_to_image(pixel_sequence: str) -> np.ndarray:
    """Convert space-separated pixel values to a 48x48 grayscale numpy image."""
    pixels = np.fromstring(pixel_sequence, sep=' ', dtype=np.uint8)
    image = pixels.reshape(TARGET_SIZE)
    return image


def save_dataset_images(csv_path: str, base_dir: str, validation_split: float = 0.12, test_split: float = 0.12,
                        random_state: int = 42) -> None:
    """Read FER2013 entries, preprocess images, and save to folder structure."""
    data = load_fer2013(csv_path)
    create_dataset_directories(base_dir)

    records = []
    for _, row in data.iterrows():
        emotion = EMOTION_LABELS.get(int(row['emotion']), None)
        if emotion is None:
            continue
        image = pixels_to_image(row['pixels'])
        records.append((image, emotion))

    images, labels = zip(*records)
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        images, labels, test_size=(validation_split + test_split), stratify=labels, random_state=random_state)
    val_size = validation_split / (validation_split + test_split)
    validation_images, test_images, validation_labels, test_labels = train_test_split(
        temp_images, temp_labels, test_size=(test_split / (validation_split + test_split)),
        stratify=temp_labels, random_state=random_state)

    def write_images(image_list, label_list, subset_name):
        for idx, (image, label) in enumerate(zip(image_list, label_list)):
            output_dir = os.path.join(base_dir, subset_name, label)
            filename = f'{label.lower()}_{idx:06d}.png'
            output_path = os.path.join(output_dir, filename)
            cv2.imwrite(output_path, image)

    write_images(train_images, train_labels, 'train')
    write_images(validation_images, validation_labels, 'validation')
    write_images(test_images, test_labels, 'test')


def verify_dataset_structure(base_dir: str) -> bool:
    """Verify that the expected dataset folder structure exists."""
    expected_subsets = ['train', 'validation', 'test']
    for subset in expected_subsets:
        subset_dir = os.path.join(base_dir, subset)
        if not os.path.isdir(subset_dir):
            return False
        for emotion in EMOTIONS:
            if not os.path.isdir(os.path.join(subset_dir, emotion)):
                return False
    return True
