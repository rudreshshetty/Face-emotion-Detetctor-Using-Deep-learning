import os
import random
import shutil

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VALID_DIR = os.path.join(DATASET_DIR, 'validation')
TEST_DIR = os.path.join(DATASET_DIR, 'test')

SPLIT = {'train': 0.8, 'validation': 0.1, 'test': 0.1}
RANDOM_SEED = 42


def ensure_dirs():
    for d in [VALID_DIR, TEST_DIR]:
        os.makedirs(d, exist_ok=True)
        for label in sorted(os.listdir(TRAIN_DIR)):
            os.makedirs(os.path.join(d, label), exist_ok=True)


def move_files():
    random.seed(RANDOM_SEED)
    for label in sorted(os.listdir(TRAIN_DIR)):
        label_dir = os.path.join(TRAIN_DIR, label)
        if not os.path.isdir(label_dir):
            continue
        files = [f for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))]
        random.shuffle(files)
        n = len(files)
        n_train = int(n * SPLIT['train'])
        n_val = int(n * SPLIT['validation'])

        validation_files = files[n_train:n_train + n_val]
        test_files = files[n_train + n_val:]

        for filename in validation_files:
            src = os.path.join(label_dir, filename)
            dst = os.path.join(VALID_DIR, label, filename)
            shutil.move(src, dst)

        for filename in test_files:
            src = os.path.join(label_dir, filename)
            dst = os.path.join(TEST_DIR, label, filename)
            shutil.move(src, dst)


def print_counts():
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(DATASET_DIR, subset)
        total = 0
        print(f'\n{subset}:')
        for label in sorted(os.listdir(subset_dir)):
            label_dir = os.path.join(subset_dir, label)
            if os.path.isdir(label_dir):
                count = len([f for f in os.listdir(label_dir) if os.path.isfile(os.path.join(label_dir, f))])
                total += count
                print(f'  {label}: {count}')
        print(f'  total: {total}')


if __name__ == '__main__':
    ensure_dirs()
    move_files()
    print_counts()
