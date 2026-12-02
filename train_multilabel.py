"""Multi-label lung sound classifier (experimental).

Each spectrogram is labelled with two binary targets:
  has_crackle (0/1), has_wheeze (0/1)

Derived from the folder name:
  normal  -> [0, 0]
  crackle -> [1, 0]
  wheeze -> [0, 1]
  both    -> [1, 1]

This eliminates the forced single-label ambiguity where "both" was
neither a recording-level class nor a clean category.
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, precision_score, recall_score,
)
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler

from data_pipeline import (
    CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES, build_augmentor,
    compute_class_weights, discover_records as _discover_4class,
    sequence_for, split_records,
)

BASE_DIR = Path(__file__).resolve().parent
ML_MODEL_PATH = BASE_DIR / "respi_sense_model_multilabel.h5"

ML_LABEL_NAMES = ["crackle", "wheeze"]
ML_NUM_LABELS = len(ML_LABEL_NAMES)

# Folder -> multi-label mapping
FOLDER_TO_ML = {
    "normal": [0, 0],
    "crackle": [1, 0],
    "wheeze": [0, 1],
    "both": [1, 1],
}


def discover_multilabel(data_dir=None):
    """Discover records with multi-label targets."""
    from data_pipeline import DATA_DIR, patient_id
    if data_dir is None:
        data_dir = DATA_DIR

    records = []
    for class_name in CLASS_NAMES:
        class_dir = Path(data_dir) / class_name
        if not class_dir.exists():
            continue
        ml_target = FOLDER_TO_ML[class_name]
        for path in sorted(class_dir.glob("*.png")):
            records.append((path, ml_target, patient_id(path)))

    print(f"Discovered {len(records)} images (multi-label)")
    # Count label combinations
    from collections import Counter
    combos = Counter(tuple(r[1]) for r in records)
    for combo, count in sorted(combos.items()):
        print(f"  crackle={combo[0]} wheeze={combo[1]}: {count}")

    return records


def build_model(args):
    base_model = MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = True
    for layer in base_model.layers[:-args.fine_tune_layers]:
        layer.trainable = False

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(args.dropout)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(args.dropout * 0.5)(x)
    outputs = layers.Dense(ML_NUM_LABELS, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)
    return model


def ml_sequence_for(records, indices, batch_size, augmentor, seed=0, shuffle=True):
    """Sequence that yields multi-label targets."""
    import math
    from keras.utils import PyDataset

    class MLSequence(PyDataset):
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
            labels = np.zeros((len(selected), ML_NUM_LABELS), dtype="float32")

            for slot, record_index in enumerate(selected):
                path, ml_target, _ = self.records[record_index]
                with __import__("PIL.Image", fromlist=["Image"]).open(path) as handle:
                    raw = np.asarray(handle.convert("RGB").resize(IMAGE_SIZE, __import__("PIL.Image", fromlist=["Image"]).BILINEAR), dtype="float32")

                transformed = self.augmentor.random_transform(raw, seed=self.seed + position * 1009 + slot)
                images.append(transformed)
                labels[slot] = ml_target

            return np.stack(images) / 255.0, labels

    return MLSequence()


def multilabel_to_4class(ml_preds, threshold=0.5):
    """Convert multi-label predictions back to 4-class for comparison."""
    result = []
    for pred in ml_preds:
        crackle = pred[0] >= threshold
        wheeze = pred[1] >= threshold
        if crackle and wheeze:
            result.append(0)  # both
        elif crackle:
            result.append(1)  # crackle
        elif wheeze:
            result.append(3)  # wheeze
        else:
            result.append(2)  # normal
    return np.array(result)


def ml_to_4class_true(ml_labels):
    """Convert multi-label ground truth to 4-class."""
    result = []
    for label in ml_labels:
        crackle = label[0] >= 0.5
        wheeze = label[1] >= 0.5
        if crackle and wheeze:
            result.append(0)  # both
        elif crackle:
            result.append(1)  # crackle
        elif wheeze:
            result.append(3)  # wheeze
        else:
            result.append(2)  # normal
    return np.array(result)


def report_ml(title, true_ml, pred_ml, threshold=0.5):
    """Report multi-label metrics."""
    true_4class = np.array(ml_to_4class_true(true_ml), dtype=int).ravel()
    pred_4class = np.array(multilabel_to_4class(pred_ml, threshold), dtype=int).ravel()

    accuracy = float((pred_4class == true_4class).mean())
    macro_f1 = float(f1_score(true_4class, pred_4class, average="macro", zero_division=0))
    per_class_f1 = f1_score(true_4class, pred_4class, average=None, labels=range(4), zero_division=0)

    print(f"\n{title}")
    print(f"  4-class accuracy={accuracy:.4f}  macro_f1={macro_f1:.4f}")
    print("  f1 per class: " + "  ".join(f"{name}={score:.3f}" for name, score in zip(CLASS_NAMES, per_class_f1)))

    # Multi-label metrics (per-label)
    for i, name in enumerate(ML_LABEL_NAMES):
        pred_binary = (pred_ml[:, i] >= threshold).astype(int)
        true_binary = (true_ml[:, i] >= 0.5).astype(int)
        p = precision_score(true_binary, pred_binary, zero_division=0)
        r = recall_score(true_binary, pred_binary, zero_division=0)
        f = f1_score(true_binary, pred_binary, zero_division=0)
        print(f"  {name}: precision={p:.3f} recall={r:.3f} f1={f:.3f}")

    print(classification_report(true_4class, pred_4class, target_names=CLASS_NAMES, digits=3, zero_division=0))
    matrix = confusion_matrix(true_4class, pred_4class, labels=range(4))
    print("  confusion matrix (rows = truth, columns = prediction)")
    print("  " + " " * 8 + "".join(f"{name:>9}" for name in CLASS_NAMES))
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {name:>7}  " + "".join(f"{value:>9}" for value in matrix[index]))

    counts = np.bincount(pred_4class, minlength=4)
    print("  predicted counts: " + ", ".join(f"{n}={c}" for n, c in zip(CLASS_NAMES, counts)))

    return {"accuracy": accuracy, "macro_f1": macro_f1}


def parse_args():
    parser = argparse.ArgumentParser(description="Train multi-label respiratory classifier (experimental)")
    parser.add_argument("--model-out", default=str(ML_MODEL_PATH))
    parser.add_argument("--save", action="store_true", default=True)
    parser.add_argument("--no-save", dest="save", action="store_false")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--cv-folds", type=int, default=0)
    parser.add_argument("--cv-epochs", type=int, default=20)
    parser.add_argument("--train-all", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fine-tune-layers", type=int, default=40)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--class-weight-strength", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def ml_grouped_folds(records, folds=5, seed=42):
    """Grouped k-fold split using derived single-class labels for stratification."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    strat_labels = []
    for r in records:
        ml = r[1]
        crackle, wheeze = ml[0], ml[1]
        if crackle and wheeze:
            strat_labels.append(0)
        elif crackle:
            strat_labels.append(1)
        elif wheeze:
            strat_labels.append(3)
        else:
            strat_labels.append(2)

    labels = np.array(strat_labels)
    groups = np.array([r[2] for r in records])

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [(list(train), list(test)) for train, test in splitter.split(np.zeros(len(records)), labels, groups)]


def ml_split_records(records, folds=5, seed=42, test_fold=0, val_fold=1):
    """Patient-disjoint split for multi-label records."""
    splits = ml_grouped_folds(records, folds=folds, seed=seed)

    train_indices = []
    validation_indices = splits[val_fold][1]
    test_indices = splits[test_fold][1]

    for position, (_, held_out) in enumerate(splits):
        if position not in (test_fold, val_fold):
            train_indices.extend(held_out)

    train_patients = {records[index][2] for index in train_indices}
    val_patients = {records[index][2] for index in validation_indices}
    test_patients = {records[index][2] for index in test_indices}

    if train_patients & val_patients:
        raise ValueError(f"patient leakage between train and val: {len(train_patients & val_patients)}")
    if train_patients & test_patients:
        raise ValueError(f"patient leakage between train and test: {len(train_patients & test_patients)}")
    if val_patients & test_patients:
        raise ValueError(f"patient leakage between val and test: {len(val_patients & test_patients)}")

    return sorted(train_indices), sorted(validation_indices), sorted(test_indices)
    """Grouped k-fold split using derived single-class labels for stratification."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    # Derive single-class label from multi-label target for stratification
    strat_labels = []
    for r in records:
        ml = r[1]
        crackle, wheeze = ml[0], ml[1]
        if crackle and wheeze:
            strat_labels.append(0)  # both
        elif crackle:
            strat_labels.append(1)  # crackle
        elif wheeze:
            strat_labels.append(3)  # wheeze
        else:
            strat_labels.append(2)  # normal

    labels = np.array(strat_labels)
    groups = np.array([r[2] for r in records])

    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return [(list(train), list(test)) for train, test in splitter.split(np.zeros(len(records)), labels, groups)]


def main():
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    records = discover_multilabel()
    print(f"records: {len(records)}")

    if args.cv_folds:
        splits = ml_grouped_folds(records, folds=args.cv_folds, seed=args.seed)
        fold_metrics = []

        for position, (_, held_out) in enumerate(splits):
            training_indices = [index for order, (_, other) in enumerate(splits) if order != position for index in other]
            training_patients = {records[index][2] for index in training_indices}
            held_patients = {records[index][2] for index in held_out}
            if training_patients & held_patients:
                raise ValueError(f"fold {position}: patient leakage")

            train_seq = ml_sequence_for(records, training_indices, args.batch_size, build_augmentor(True), seed=args.seed + position)
            eval_seq = ml_sequence_for(records, held_out, args.batch_size, build_augmentor(False), seed=args.seed)

            model = build_model(args)
            model.compile(
                optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
                loss=tf.keras.losses.BinaryCrossentropy(),
                metrics=["accuracy"],
            )

            # Class weights for multi-label
            labels_arr = np.array([r[1] for r in records])
            train_labels = labels_arr[training_indices]
            pos_counts = train_labels.sum(axis=0)
            neg_counts = len(train_labels) - pos_counts
            pos_weights = neg_counts / np.maximum(pos_counts, 1)
            class_weights = {i: float(pos_weights[i]) for i in range(ML_NUM_LABELS)}

            model.fit(train_seq, epochs=args.cv_epochs, class_weight=class_weights, verbose=0)

            # Predict
            true_ml = []
            pred_ml = []
            for pos in range(len(eval_seq)):
                imgs, lbls = eval_seq[pos]
                probs = model.predict(imgs, verbose=0)
                true_ml.append(lbls)
                pred_ml.append(probs)
            true_ml = np.concatenate(true_ml)
            pred_ml = np.concatenate(pred_ml)

            metrics = report_ml(f"FOLD {position + 1}/{args.cv_folds}", true_ml, pred_ml)
            fold_metrics.append(metrics)

        accs = [m["accuracy"] for m in fold_metrics]
        f1s = [m["macro_f1"] for m in fold_metrics]
        print(f"\n{'='*60}")
        print(f"CV SUMMARY ({args.cv_folds} folds, {args.cv_epochs} epochs)")
        print(f"{'='*60}")
        print(f"  accuracy  mean={np.mean(accs):.4f}  std={np.std(accs):.4f}")
        print(f"  macro_f1  mean={np.mean(f1s):.4f}  std={np.std(f1s):.4f}")
        return

    if args.train_all:
        all_indices = list(range(len(records)))
        train_seq = ml_sequence_for(records, all_indices, args.batch_size, build_augmentor(True), seed=args.seed)
        labels_arr = np.array([r[1] for r in records])
        pos_counts = labels_arr.sum(axis=0)
        neg_counts = len(labels_arr) - pos_counts
        pos_weights = neg_counts / np.maximum(pos_counts, 1)
        class_weights = {i: float(pos_weights[i]) for i in range(ML_NUM_LABELS)}

        model = build_model(args)
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=["accuracy"],
        )
        model.fit(train_seq, epochs=args.cv_epochs, class_weight=class_weights, verbose=0 if args.quiet else 2)
        if args.save:
            model.save(args.model_out)
            print(f"saved model to {args.model_out}")
        return

    # Single split
    train_idx, val_idx, test_idx = ml_split_records(records, seed=args.seed)
    train_seq = ml_sequence_for(records, train_idx, args.batch_size, build_augmentor(True), seed=args.seed)
    val_seq = ml_sequence_for(records, val_idx, args.batch_size, build_augmentor(False), seed=args.seed)
    test_seq = ml_sequence_for(records, test_idx, args.batch_size, build_augmentor(False), seed=args.seed)

    labels_arr = np.array([r[1] for r in records])
    train_labels = labels_arr[train_idx]
    pos_counts = train_labels.sum(axis=0)
    neg_counts = len(train_labels) - pos_counts
    pos_weights = neg_counts / np.maximum(pos_counts, 1)
    class_weights = {i: float(pos_weights[i]) for i in range(ML_NUM_LABELS)}

    model = build_model(args)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )
    model.fit(
        train_seq,
        epochs=args.epochs,
        validation_data=val_seq,
        class_weight=class_weights,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=args.patience, restore_best_weights=True),
            LearningRateScheduler(lambda e, lr: lr * 0.95, verbose=0),
        ],
        verbose=0 if args.quiet else 2,
    )

    # Evaluate
    for name, seq in [("VALIDATION", val_seq), ("HELD-OUT TEST", test_seq)]:
        true_ml, pred_ml = [], []
        for pos in range(len(seq)):
            imgs, lbls = seq[pos]
            probs = model.predict(imgs, verbose=0)
            true_ml.append(lbls)
            pred_ml.append(probs)
        true_ml = np.concatenate(true_ml)
        pred_ml = np.concatenate(pred_ml)
        report_ml(name, true_ml, pred_ml)

    if args.save:
        model.save(args.model_out)
        print(f"saved model to {args.model_out}")


if __name__ == "__main__":
    main()
