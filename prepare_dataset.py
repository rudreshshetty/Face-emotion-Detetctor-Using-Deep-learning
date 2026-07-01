import os
from preprocess import save_dataset_images

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'dataset', 'fer2013.csv')
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f'FER2013 dataset file not found: {CSV_PATH}.\n'
            'Download the FER2013 CSV and place it in dataset/fer2013.csv.'
        )

    save_dataset_images(CSV_PATH, DATASET_DIR)
    print('Dataset preparation complete. Train/validation/test folders are ready.')


if __name__ == '__main__':
    main()
