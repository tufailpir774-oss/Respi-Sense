import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, LearningRateScheduler
import math

def cosine_annealing(epoch, lr):
    """Cosine annealing learning rate schedule."""
    min_lr = 1e-6
    max_lr = lr
    T = 10  # period
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * (epoch % T) / T))

from data_pipeline import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_CLASSES,
    build_augmentor,
    compute_class_weights,
    discover_records,
    sequence_for,
    split_records,
)

BASE_DIR = Path(__file__).resolve().parent
FOLD_DIR = BASE_DIR / "fold_models"

DEFAULTS = {
    "batch_size": 16,
    "epochs": 100,
    "patience": 15,
    "learning_rate": 1e-4,
    "fine_tune_layers": 40,
    "dropout": 0.3,
    "label_smoothing": 0.05,
    "class_weight_strength": 0.75,
    "seed": 42,
}


def focal_loss(gamma=2.0, alpha=None):
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        cross_entropy = -y_true * tf.math.log(y_pred)
        if alpha is not None:
            alpha_tensor = tf.constant(alpha, dtype=tf.float32)
            cross_entropy = cross_entropy * alpha_tensor
        loss = tf.math.pow(1.0 - y_pred, gamma) * cross_entropy
        return tf.reduce_sum(loss, axis=1)
    return loss


def parse_args():
    parser = argparse.ArgumentParser(description="Train the respiratory spectrogram classifier")
    parser.add_argument("--model-out", default=str(MODEL_PATH), help="Where to save the trained model")
    parser.add_argument("--save", action="store_true", default=True, help="Save the model after training")
    parser.add_argument("--no-save", dest="save", action="store_false", help="Skip saving")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch output")
    parser.add_argument("--cv-folds", type=int, default=0,
                        help="Run k-fold grouped cross-validation with a fixed epoch budget")
    parser.add_argument("--cv-epochs", type=int, default=20,
                        help="Epochs per CV fold; fixed epochs avoid early-stopping leakage")
    parser.add_argument("--cv-only", action="store_true",
                        help="Run only cross-validation; do not train or save the production model")
    parser.add_argument("--train-all", action="store_true",
                        help="Train the deployed model on every image for a fixed epoch budget")
    parser.add_argument("--save-folds", action="store_true",
                        help="Save each cross-validation fold model for later ensembling")
    parser.add_argument("--fold-dir", default=str(FOLD_DIR),
                        help="Directory that receives fold_N.h5 when --save-folds is set")
    parser.add_argument("--backbone", default="mobilenet", choices=["mobilenet", "efficientnet"],
                        help="Backbone architecture")

    for name, value in DEFAULTS.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, float):
            parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
        else:
            parser.add_argument(f"--{name.replace('_', '-')}", type=int, default=value)

    return parser.parse_args()


def build_model(args):
    if getattr(args, "backbone", "mobilenet") == "efficientnet":
        base_model = EfficientNetB0(
            input_shape=(*IMAGE_SIZE, 3),
            include_top=False,
            weights="imagenet",
        )
    else:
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
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model


def predict(model, sequence, tta=1, seed=0):
    true_labels = []
    predictions = []

    for position in range(len(sequence)):
        batch_images, batch_labels = sequence[position]
        probabilities = np.zeros((len(batch_images), NUM_CLASSES), dtype="float64")

        for copy in range(tta):
            probabilities += model.predict(batch_images, verbose=0)

        true_labels.extend(batch_labels.argmax(axis=1).tolist())
        predictions.extend(probabilities.argmax(axis=1).tolist())

    return np.array(true_labels), np.array(predictions)


def report(title, true_labels, predictions, verbose=True):
    accuracy = float((predictions == true_labels).mean())
    macro_f1 = float(f1_score(true_labels, predictions, average="macro", zero_division=0))
    per_class_f1 = f1_score(true_labels, predictions, average=None, labels=range(NUM_CLASSES), zero_division=0)

    print(f"\n{title}")
    print(f"  accuracy={accuracy:.4f}  macro_f1={macro_f1:.4f}")
    print("  f1 per class: " + "  ".join(f"{name}={score:.3f}" for name, score in zip(CLASS_NAMES, per_class_f1)))

    if verbose:
        print(classification_report(true_labels, predictions, target_names=CLASS_NAMES, digits=3, zero_division=0))
        matrix = confusion_matrix(true_labels, predictions, labels=range(NUM_CLASSES))
        print("  confusion matrix (rows = truth, columns = prediction)")
        print("  " + " " * 8 + "".join(f"{name:>9}" for name in CLASS_NAMES))
        for index, name in enumerate(CLASS_NAMES):
            print(f"  {name:>7}  " + "".join(f"{value:>9}" for value in matrix[index]))

    counts = np.bincount(predictions, minlength=NUM_CLASSES)
    print("  predicted counts: " + ", ".join(f"{n}={c}" for n, c in zip(CLASS_NAMES, counts)))
    never = [name for name, count in zip(CLASS_NAMES, counts) if count == 0]
    if never:
        print(f"  WARNING: never predicted -> {never}")

    return {"accuracy": accuracy, "macro_f1": macro_f1, "per_class_f1": per_class_f1}


def cross_validate(args, records):
    """Grouped k-fold CV with a fixed epoch budget.

    No early stopping is used, so the evaluated fold never influences training.
    Each fold trains on (folds-1)/folds of the patients.
    Per-fold metrics are saved to cv_results_icbhi.json.
    """
    from data_pipeline import grouped_folds

    splits = grouped_folds(records, folds=args.cv_folds, seed=args.seed)
    fold_metrics = []
    fold_results = []

    for position, (_, held_out) in enumerate(splits):
        training_indices = [index for order, (_, other) in enumerate(splits) if order != position for index in other]
        training_patients = {records[index][2] for index in training_indices}
        held_patients = {records[index][2] for index in held_out}
        if training_patients & held_patients:
            raise ValueError(f"fold {position}: patient leakage into the evaluated fold: {len(training_patients & held_patients)}")

        train_sequence = sequence_for(
            records, training_indices, args.batch_size, build_augmentor(True), seed=args.seed + position
        )
        eval_sequence = sequence_for(
            records, held_out, args.batch_size, build_augmentor(False), seed=args.seed
        )

        model = build_model(args)
        class_weights = compute_class_weights(
            [record[1] for record in records], training_indices, strength=args.class_weight_strength
        )
        alpha = [class_weights[i] for i in range(NUM_CLASSES)]
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
            loss=focal_loss(gamma=2.0, alpha=alpha),
            metrics=["accuracy"],
        )
        model.fit(train_sequence, epochs=args.cv_epochs, class_weight=class_weights, verbose=0 if args.quiet else 2)

        labels_true, predictions = predict(model, eval_sequence)

        # Compute metrics consistently
        accuracy = float((predictions == labels_true).mean())
        macro_f1 = float(f1_score(labels_true, predictions, average="macro", zero_division=0))
        per_class_precision = precision_score(labels_true, predictions, average=None, labels=range(NUM_CLASSES), zero_division=0)
        per_class_recall = recall_score(labels_true, predictions, average=None, labels=range(NUM_CLASSES), zero_division=0)
        per_class_f1 = f1_score(labels_true, predictions, average=None, labels=range(NUM_CLASSES), zero_division=0)
        cm = confusion_matrix(labels_true, predictions, labels=range(NUM_CLASSES))
        predicted_counts = np.bincount(predictions, minlength=NUM_CLASSES).tolist()
        support_counts = np.bincount(labels_true, minlength=NUM_CLASSES).tolist()

        metrics = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "per_class_f1": per_class_f1,
        }
        fold_metrics.append(metrics)

        # Build detailed result for JSON
        fold_result = {
            "fold": position + 1,
            "train_images": len(training_indices),
            "eval_images": len(held_out),
            "train_patients": len(training_patients),
            "eval_patients": len(held_patients),
            "patient_overlap": 0,
            "accuracy": round(accuracy, 6),
            "macro_f1": round(macro_f1, 6),
            "per_class": {},
            "confusion_matrix": cm.tolist(),
            "predicted_counts": {name: int(predicted_counts[idx]) for idx, name in enumerate(CLASS_NAMES)},
            "epochs": args.cv_epochs,
            "seed": args.seed,
        }
        for idx, name in enumerate(CLASS_NAMES):
            fold_result["per_class"][name] = {
                "precision": round(float(per_class_precision[idx]), 6),
                "recall": round(float(per_class_recall[idx]), 6),
                "f1": round(float(per_class_f1[idx]), 6),
                "support": int(support_counts[idx]),
            }
        fold_results.append(fold_result)

        report(f"FOLD {position + 1}/{args.cv_folds} "
               f"(train={len(training_indices)} eval={len(held_out)}, "
               f"patients train={len(training_patients)} eval={len(held_patients)})",
               labels_true, predictions, verbose=False)

        if args.save_folds:
            fold_path = Path(args.fold_dir) / f"fold_{position + 1}.h5"
            fold_path.parent.mkdir(parents=True, exist_ok=True)
            model.save(fold_path)
            print(f"  saved fold model -> {fold_path}")

    accuracies = [item["accuracy"] for item in fold_metrics]
    macro_f1s = [item["macro_f1"] for item in fold_metrics]
    print(f"\n{'=' * 60}\nCROSS-VALIDATION SUMMARY ({args.cv_folds} grouped folds, "
          f"{args.cv_epochs} epochs each)\n{'=' * 60}")
    print(f"  accuracy  mean={np.mean(accuracies):.4f}  std={np.std(accuracies):.4f}  "
          f"min={np.min(accuracies):.4f}  max={np.max(accuracies):.4f}")
    print(f"  macro_f1  mean={np.mean(macro_f1s):.4f}  std={np.std(macro_f1s):.4f}")
    print("  per-class f1 mean: " + "  ".join(
        f"{name}={np.mean([item['per_class_f1'][index] for item in fold_metrics]):.3f}"
        for index, name in enumerate(CLASS_NAMES)
    ))

    # Save CV results to JSON
    summary = {
        "class_order": CLASS_NAMES,
        "cv_folds": args.cv_folds,
        "cv_epochs": args.cv_epochs,
        "seed": args.seed,
        "image_size": list(IMAGE_SIZE),
        "total_images": len(records),
        "total_recordings": len({recording_id(r[0]) for r in records}),
        "total_patients": len({r[2] for r in records}),
        "folds": fold_results,
        "summary": {
            "accuracy_mean": round(float(np.mean(accuracies)), 6),
            "accuracy_std": round(float(np.std(accuracies)), 6),
            "accuracy_min": round(float(np.min(accuracies)), 6),
            "accuracy_max": round(float(np.max(accuracies)), 6),
            "macro_f1_mean": round(float(np.mean(macro_f1s)), 6),
            "macro_f1_std": round(float(np.std(macro_f1s)), 6),
            "per_class_f1_mean": {
                name: round(float(np.mean([fr["per_class"][name]["f1"] for fr in fold_results])), 6)
                for name in CLASS_NAMES
            },
        },
    }

    results_path = BASE_DIR / "cv_results_icbhi.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  CV results saved to {results_path}")

    if args.save_folds:
        print(f"\n  fold models saved to {args.fold_dir}")
        print("  NOTE: averaging all fold models gives NO honest score here. Every fold model")
        print("  trained on the other folds, so each has already seen the patients of every")
        print("  other fold. The mean above is the only unbiased estimate; scoring the ensemble")
        print("  needs nested cross-validation.")
    return float(np.mean(accuracies)), float(np.mean(macro_f1s))


def main():
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    records = discover_records()
    print(f"records: {len(records)}")
    print("class distribution: " + ", ".join(
        f"{name}={count}" for name, count in zip(
            CLASS_NAMES, np.bincount([r[1] for r in records], minlength=NUM_CLASSES)
        )
    ))

    if args.cv_folds:
        cross_validate(args, records)
        if getattr(args, "cv_only", False):
            return

    if args.train_all:
        all_indices = list(range(len(records)))
        sequence = sequence_for(
            records, all_indices, args.batch_size, build_augmentor(True), seed=args.seed
        )
        weights = compute_class_weights(
            [record[1] for record in records], all_indices, strength=args.class_weight_strength
        )
        alpha = [weights[i] for i in range(NUM_CLASSES)]
        print(f"training on all {len(all_indices)} images for {args.cv_epochs} epochs")
        model = build_model(args)
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
            loss=focal_loss(gamma=2.0, alpha=alpha),
            metrics=["accuracy"],
        )
        model.fit(sequence, epochs=args.cv_epochs, class_weight=weights,
                  verbose=0 if args.quiet else 2)
        if args.save:
            model.save(args.model_out)
            print(f"saved model to {args.model_out}")
        return

    train_indices, val_indices, test_indices = split_records(records, seed=args.seed)

    def patients(indices):
        return {records[index][2] for index in indices}

    print(f"split: train={len(train_indices)} val={len(val_indices)} test={len(test_indices)}")
    print(f"  patients train={len(patients(train_indices))} val={len(patients(val_indices))} test={len(patients(test_indices))}")
    print(f"  patient overlap train/test: {len(patients(train_indices) & patients(test_indices))}")

    train_sequence = sequence_for(records, train_indices, args.batch_size, build_augmentor(True), seed=args.seed)
    val_sequence = sequence_for(records, val_indices, args.batch_size, build_augmentor(False), seed=args.seed)
    test_sequence = sequence_for(records, test_indices, args.batch_size, build_augmentor(False), seed=args.seed)

    labels = [record[1] for record in records]
    class_weights = compute_class_weights(labels, train_indices, strength=args.class_weight_strength)
    print(f"class weights: { {k: round(v, 3) for k, v in class_weights.items()} }")

    alpha = [class_weights[i] for i in range(NUM_CLASSES)]
    model = build_model(args)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=1e-4),
        loss=focal_loss(gamma=2.0, alpha=alpha),
        metrics=["accuracy"],
    )
    model.fit(
        train_sequence,
        epochs=args.epochs,
        validation_data=val_sequence,
        class_weight=class_weights,
        callbacks=[
            EarlyStopping(monitor="val_accuracy", patience=args.patience, restore_best_weights=True),
            LearningRateScheduler(cosine_annealing, verbose=0),
        ],
        verbose=0 if args.quiet else 2,
    )

    val_labels, val_predictions = predict(model, val_sequence)
    report("VALIDATION (used for model selection)", val_labels, val_predictions, verbose=False)

    test_labels, test_predictions = predict(model, test_sequence)
    report("HELD-OUT TEST (patient-disjoint, never used for training or selection)", test_labels, test_predictions)

    if args.save:
        model.save(args.model_out)
        print(f"saved model to {args.model_out}")


if __name__ == "__main__":
    main()