import math
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]
IMAGE_SIZE = (224, 224)
NUM_CLASSES = len(CLASS_NAMES)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "datasets"
MODEL_PATH = BASE_DIR / "respi_sense_model.h5"

PATIENT_TOKENS = 1


def recording_id(path):
    """Extract recording ID from filename: 101_1b1_Al_sc_Meditron_0.png -> 101_1b1_Al_sc_Meditron"""
    return "_".join(path.stem.split("_")[:-1])


def patient_id(path):
    """Extract patient ID from filename: 101_1b1_Al_sc_Meditron_0.png -> 101"""
    return path.stem.split("_")[0]


def discover_records(data_dir=DATA_DIR):
    """Discover records and assign recording-level labels.

    A recording is assigned a single label based on all its cycles:
    - If it has cycles in both 'crackle' AND 'wheeze' -> 'both'
    - If only crackle cycles -> 'crackle'
    - If only wheeze cycles -> 'wheeze'
    - If only normal cycles -> 'normal'

    This eliminates the ambiguity where the same recording appears in multiple class folders.
    """
    class_to_index = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    recording_classes = defaultdict(set)
    recording_paths = defaultdict(list)
    recording_patients = {}

    # First pass: collect all paths per recording
    for class_name in CLASS_NAMES:
        class_dir = Path(data_dir) / class_name
        if not class_dir.exists():
            continue
        for path in sorted(class_dir.glob("*.png")):
            rec_id = recording_id(path)
            recording_classes[rec_id].add(class_name)
            recording_paths[rec_id].append(path)
            recording_patients[rec_id] = patient_id(path)

    # Assign single label per recording based on clinical logic
    # Respect the "both" folder: if any cycle was labeled "both", the recording is "both".
    # Otherwise fall back to crackle+wheeze co-occurrence.
    recording_labels = {}
    for rec_id, classes in recording_classes.items():
        has_crackle = "crackle" in classes
        has_wheeze = "wheeze" in classes
        has_both = "both" in classes

        if has_both:
            label = "both"
        elif has_crackle and has_wheeze:
            label = "both"
        elif has_crackle:
            label = "crackle"
        elif has_wheeze:
            label = "wheeze"
        else:
            label = "normal"
        recording_labels[rec_id] = class_to_index[label]

    # Build records list: one entry per image, but with recording-level label
    records = []
    for rec_id, paths in recording_paths.items():
        label = recording_labels[rec_id]
        patient = recording_patients[rec_id]
        for path in paths:
            records.append((path, label, patient))

    print(f"Discovered {len(records)} images from {len(recording_paths)} unique recordings")
    label_counts = np.bincount([r[1] for r in records], minlength=NUM_CLASSES)
    for name, count in zip(CLASS_NAMES, label_counts):
        print(f"  {name}: {count}")
    unique_rec_labels = np.bincount(list(recording_labels.values()), minlength=NUM_CLASSES)
    print(f"Unique recordings per class: " + ", ".join(f"{name}={count}" for name, count in zip(CLASS_NAMES, unique_rec_labels)))

    return records


def grouped_folds(records, folds=5, seed=42):
    labels = np.array([record[1] for record in records])
    groups = np.array([record[2] for record in records])

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [(list(train), list(test)) for train, test in splitter.split(np.zeros(len(records)), labels, groups)]


def split_records(records, folds=5, seed=42, test_fold=0, val_fold=1):
    """Return (train, validation, test) index lists with disjoint patient groups.

    `test_fold` is the only split used for reported metrics. `val_fold` drives early
    stopping and hyperparameter selection. Training uses the remaining folds.
    """
    splits = grouped_folds(records, folds=folds, seed=seed)

    train_indices = []
    validation_indices = splits[val_fold][1]
    test_indices = splits[test_fold][1]

    for position, (_, held_out) in enumerate(splits):
        if position not in (test_fold, val_fold):
            train_indices.extend(held_out)

    train_patients = {records[index][2] for index in train_indices}
    val_patients = {records[index][2] for index in validation_indices}
    test_patients = {records[index][2] for index in test_indices}

    for name, indices, patients in (
        ("train", train_indices, train_patients),
        ("val", validation_indices, val_patients),
        ("test", test_indices, test_patients),
    ):
        if not indices:
            raise ValueError(f"{name} split is empty")

    if train_patients & val_patients:
        raise ValueError(f"patient leakage between train and val: {len(train_patients & val_patients)}")
    if train_patients & test_patients:
        raise ValueError(f"patient leakage between train and test: {len(train_patients & test_patients)}")
    if val_patients & test_patients:
        raise ValueError(f"patient leakage between val and test: {len(val_patients & test_patients)}")

    return sorted(train_indices), sorted(validation_indices), sorted(test_indices)


def compute_class_weights(labels, indices, num_classes=NUM_CLASSES, strength=0.5):
    counts = np.bincount(np.asarray(labels)[indices], minlength=num_classes).astype("float64")
    total = counts.sum()
    balanced = total / (num_classes * np.maximum(counts, 1.0))
    weights = balanced ** strength
    weights = weights / weights.mean()
    return {index: float(weight) for index, weight in enumerate(weights)}


def spectrogram_array(source, image_size=IMAGE_SIZE):
    with Image.open(source) as handle:
        image = handle.convert("RGB").resize(tuple(image_size), Image.BILINEAR)
        array = np.asarray(image, dtype="float32")
    return array / 255.0


def mixup(images, labels, alpha=0.2):
    """Apply mixup augmentation to a batch of images and labels."""
    import numpy as np
    batch_size = images.shape[0]
    lam = np.random.beta(alpha, alpha, size=batch_size)
    lam = np.maximum(lam, 1 - lam)
    lam = lam.reshape(-1, 1, 1, 1)

    indices = np.random.permutation(batch_size)
    mixed_images = lam * images + (1 - lam) * images[indices]
    mixed_labels = lam.reshape(-1, 1) * labels + (1 - lam.reshape(-1, 1)) * labels[indices]

    return mixed_images, mixed_labels


def build_augmentor(training):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    if not training:
        return ImageDataGenerator()

    return ImageDataGenerator(
        horizontal_flip=True,
        vertical_flip=False,
        width_shift_range=0.10,
        height_shift_range=0.10,
        zoom_range=0.15,
        rotation_range=15,
        brightness_range=(0.7, 1.3),
        fill_mode="reflect",
    )


def sequence_for(records, indices, batch_size, augmentor, seed=0, shuffle=True):
    from keras.utils import PyDataset

    class SpectrogramSequence(PyDataset):
        def __init__(self):
            super().__init__()
            self.records = list(records)
            self.shuffle = shuffle
            self.batch_size = batch_size
            self.augmentor = augmentor
            self.seed = seed
            self.base_indices = list(indices)
            self.rng = np.random.default_rng(seed)
            self.order = self._new_order()

        def _new_order(self):
            order = list(self.base_indices)
            if self.shuffle:
                self.rng.shuffle(order)
            return order

        def __len__(self):
            return math.ceil(len(self.base_indices) / self.batch_size)

        def __getitem__(self, position):
            if position == 0:
                self.order = self._new_order()

            selected = self.order[position * self.batch_size : (position + 1) * self.batch_size]

            images = []
            labels = np.zeros((len(selected), NUM_CLASSES), dtype="float32")

            for slot, record_index in enumerate(selected):
                path, class_index, _ = self.records[record_index]

                with Image.open(path) as handle:
                    raw = np.asarray(handle.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR), dtype="float32")

                transformed = self.augmentor.random_transform(
                    raw,
                    seed=self.seed + position * 1009 + slot,
                )
                images.append(transformed)
                labels[slot, class_index] = 1.0

            return np.stack(images) / 255.0, labels

    return SpectrogramSequence()