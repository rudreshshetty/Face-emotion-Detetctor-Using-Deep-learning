import json
import os
import pickle
from datetime import datetime
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns
import numpy as np
from emotion_model import build_emotion_model
from dataset_split import ensure_dirs, move_files

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
GRAPHS_DIR = os.path.join(BASE_DIR, 'graphs')

BATCH_SIZE = 32
IMAGE_SIZE = (96, 96)
NUM_CLASSES = 7
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 15
FINE_TUNE_AT = 100


def create_directories():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(GRAPHS_DIR, exist_ok=True)


def ensure_data_split():
    validation_dir = os.path.join(DATASET_DIR, 'validation')
    test_dir = os.path.join(DATASET_DIR, 'test')
    if not os.path.isdir(validation_dir) or not os.path.isdir(test_dir):
        print('Validation/test folders missing. Splitting training data now.')
        ensure_dirs()
        move_files()


def build_data_generators():
    train_dir = os.path.join(DATASET_DIR, 'train')
    validation_dir = os.path.join(DATASET_DIR, 'validation')
    test_dir = os.path.join(DATASET_DIR, 'test')

    ensure_data_split()

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        validation_split=0.15
    )

    valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input, validation_split=0.15)

    if os.path.isdir(validation_dir) and os.path.isdir(test_dir):
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMAGE_SIZE,
            color_mode='rgb',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        validation_generator = valid_datagen.flow_from_directory(
            validation_dir,
            target_size=IMAGE_SIZE,
            color_mode='rgb',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        test_generator = valid_datagen.flow_from_directory(
            test_dir,
            target_size=IMAGE_SIZE,
            color_mode='rgb',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=False
        )
    else:
        print('Warning: validation or test folders not found. Using training folder split for validation.')
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMAGE_SIZE,
            color_mode='rgb',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=True,
            subset='training'
        )

        validation_generator = valid_datagen.flow_from_directory(
            train_dir,
            target_size=IMAGE_SIZE,
            color_mode='rgb',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=False,
            subset='validation'
        )

        if os.path.isdir(test_dir):
            test_generator = valid_datagen.flow_from_directory(
                test_dir,
                target_size=IMAGE_SIZE,
                color_mode='rgb',
                class_mode='categorical',
                batch_size=BATCH_SIZE,
                shuffle=False
            )
        else:
            print('Warning: test folder not found. Using validation set as test set.')
            test_generator = validation_generator

    return train_generator, validation_generator, test_generator


def plot_training_history(history, prefix='training'):
    accuracy_path = os.path.join(GRAPHS_DIR, f'{prefix}_accuracy.png')
    loss_path = os.path.join(GRAPHS_DIR, f'{prefix}_loss.png')

    plt.figure(figsize=(10, 5))
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.savefig(accuracy_path)
    plt.close()

    plt.figure(figsize=(10, 5))
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(loss_path)
    plt.close()


def save_history(history, prefix='training'):
    history_path = os.path.join(GRAPHS_DIR, f'{prefix}_history.pkl')
    with open(history_path, 'wb') as file:
        pickle.dump(history.history, file)


def save_class_mapping(class_indices):
    mapping_path = os.path.join(MODEL_DIR, 'class_indices.json')
    with open(mapping_path, 'w') as file:
        json.dump(class_indices, file, indent=2)
    print(f'Saved class mapping to {mapping_path}: {class_indices}')


def get_class_weights(generator):
    class_indices = generator.class_indices
    if not hasattr(generator, 'classes') or len(generator.classes) == 0:
        return None

    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(generator.classes),
        y=generator.classes
    )
    return {index: float(weight) for index, weight in enumerate(weights)}


def evaluate_model(model, test_generator):
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes
    class_labels = list(test_generator.class_indices.keys())

    print('Classification Report:')
    print(classification_report(y_true, y_pred, target_names=class_labels))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels,
                yticklabels=class_labels)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    confusion_path = os.path.join(GRAPHS_DIR, 'confusion_matrix.png')
    plt.savefig(confusion_path)
    plt.close()


def main():
    create_directories()
    train_generator, validation_generator, test_generator = build_data_generators()

    print('Class indices used for training:')
    print(train_generator.class_indices)
    save_class_mapping(train_generator.class_indices)

    model, base_model = build_emotion_model(input_shape=(96, 96, 3), num_classes=NUM_CLASSES, train_base=False)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    checkpoint_path = os.path.join(MODEL_DIR, 'emotion_model_best.h5')
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7),
        ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
    ]

    class_weights = get_class_weights(train_generator)
    print('\n=== Initial training phase (base model frozen) ===')
    history = model.fit(
        train_generator,
        epochs=INITIAL_EPOCHS,
        validation_data=validation_generator,
        callbacks=callbacks,
        class_weight=class_weights if class_weights is not None else None,
        steps_per_epoch=len(train_generator),
        validation_steps=len(validation_generator)
    )

    model.save(os.path.join(MODEL_DIR, 'emotion_model_initial.h5'))
    save_history(history, prefix='initial')
    plot_training_history(history, prefix='initial')

    print('\n=== Fine-tuning phase (unfreeze top MobileNetV2 layers) ===')
    base_model.trainable = True
    for layer in base_model.layers[:-FINE_TUNE_AT]:
        layer.trainable = False
    for layer in base_model.layers[-FINE_TUNE_AT:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    finetune_callbacks = [
        EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7),
        ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
    ]

    fine_tune_history = model.fit(
        train_generator,
        epochs=FINE_TUNE_EPOCHS,
        validation_data=validation_generator,
        callbacks=finetune_callbacks,
        class_weight=class_weights if class_weights is not None else None,
        steps_per_epoch=len(train_generator),
        validation_steps=len(validation_generator)
    )

    model.save(os.path.join(MODEL_DIR, 'emotion_model.h5'))
    save_history(fine_tune_history, prefix='finetune')
    plot_training_history(fine_tune_history, prefix='finetune')
    evaluate_model(model, test_generator)

    print(f'Training complete. Model saved to {MODEL_DIR}.')


if __name__ == '__main__':
    main()
