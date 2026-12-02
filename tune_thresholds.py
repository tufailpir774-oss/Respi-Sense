"""Threshold tuning for the experimental multi-label model.

Tunes crackle and wheeze decision thresholds using validation data only.
Evaluates once on the held-out test set with selected thresholds.
"""
import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score

from data_pipeline import (
    CLASS_NAMES, IMAGE_SIZE, build_augmentor, discover_records,
    sequence_for, split_records,
)
from train_multilabel import (
    ML_LABEL_NAMES, ML_NUM_LABELS, discover_multilabel,
    ml_sequence_for, ml_split_records, multilabel_to_4class, ml_to_4class_true,
)

ML_MODEL_PATH = "respi_sense_model_multilabel.h5"
BASE_4CLASS_PATH = "respi_sense_model.h5"

# 1. Load model
model = tf.keras.models.load_model(ML_MODEL_PATH, compile=False)
print(f"Loaded {ML_MODEL_PATH}: output shape {model.output_shape}")

# 2. Get validation and test data
records = discover_multilabel()
train_idx, val_idx, test_idx = ml_split_records(records, seed=42)

val_seq = ml_sequence_for(records, val_idx, 16, build_augmentor(False), seed=42)
test_seq = ml_sequence_for(records, test_idx, 16, build_augmentor(False), seed=42)

# 3. Get predictions
def get_preds(seq):
    true_ml, pred_ml = [], []
    for pos in range(len(seq)):
        imgs, lbls = seq[pos]
        probs = model.predict(imgs, verbose=0)
        true_ml.append(lbls)
        pred_ml.append(probs)
    return np.concatenate(true_ml), np.concatenate(pred_ml)

val_true, val_pred = get_preds(val_seq)
test_true, test_pred = get_preds(test_seq)

print(f"Validation: {len(val_true)} samples")
print(f"Test: {len(test_true)} samples")

# 4. Tune thresholds on validation data
# Search for best threshold per label (maximize F1)
best_thresholds = [0.5, 0.5]
for i, name in enumerate(ML_LABEL_NAMES):
    best_f1 = 0
    best_t = 0.5
    for t in np.arange(0.05, 0.96, 0.01):
        preds = (val_pred[:, i] >= t).astype(int)
        trues = (val_true[:, i] >= 0.5).astype(int)
        f = f1_score(trues, preds, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_t = t
    best_thresholds[i] = best_t
    print(f"  {name}: best threshold={best_t:.2f}, val F1={best_f1:.3f}")

# Also try joint optimization (grid search)
print("\nJoint threshold grid search:")
best_joint_f1 = 0
best_joint = [0.5, 0.5]
for t0 in np.arange(0.1, 0.9, 0.05):
    for t1 in np.arange(0.1, 0.9, 0.05):
        preds = np.column_stack([
            (val_pred[:, 0] >= t0).astype(int),
            (val_pred[:, 1] >= t1).astype(int),
        ])
        # Convert to 4-class for F1
        pred_4 = multilabel_to_4class(preds.astype(float), threshold=0.5)
        # Actually use the thresholds directly
        pred_4 = []
        for p in preds:
            c, w = p[0], p[1]
            if c and w: pred_4.append(0)
            elif c: pred_4.append(1)
            elif w: pred_4.append(3)
            else: pred_4.append(2)
        pred_4 = np.array(pred_4)
        true_4 = ml_to_4class_true(val_true)
        f1 = f1_score(true_4, pred_4, average="macro", zero_division=0)
        if f1 > best_joint_f1:
            best_joint_f1 = f1
            best_joint = [t0, t1]

print(f"  Best joint thresholds: crackle={best_joint[0]:.2f}, wheeze={best_joint[1]:.2f}")
print(f"  Best joint macro F1 (val): {best_joint_f1:.4f}")

# Use joint thresholds (better for macro F1)
final_thresholds = best_joint

# 5. Evaluate on test set with selected thresholds
print(f"\n{'='*60}")
print(f"TEST SET EVALUATION (thresholds: crackle={final_thresholds[0]:.2f}, wheeze={final_thresholds[1]:.2f})")
print(f"{'='*60}")

pred_4 = []
for p in test_pred:
    c = p[0] >= final_thresholds[0]
    w = p[1] >= final_thresholds[1]
    if c and w: pred_4.append(0)
    elif c: pred_4.append(1)
    elif w: pred_4.append(3)
    else: pred_4.append(2)
pred_4 = np.array(pred_4)
true_4 = ml_to_4class_true(test_true)

accuracy = float((pred_4 == true_4).mean())
macro_f1 = float(f1_score(true_4, pred_4, average="macro", zero_division=0))
per_class_f1 = f1_score(true_4, pred_4, average=None, labels=range(4), zero_division=0)

print(f"  Accuracy: {accuracy:.4f}")
print(f"  Macro F1: {macro_f1:.4f}")
print("  F1 per class: " + "  ".join(f"{name}={score:.3f}" for name, score in zip(CLASS_NAMES, per_class_f1)))

from sklearn.metrics import classification_report, confusion_matrix
print(classification_report(true_4, pred_4, target_names=CLASS_NAMES, digits=3, zero_division=0))

matrix = confusion_matrix(true_4, pred_4, labels=range(4))
print("  Confusion matrix (rows = truth, columns = prediction)")
print("  " + " " * 8 + "".join(f"{name:>9}" for name in CLASS_NAMES))
for index, name in enumerate(CLASS_NAMES):
    print(f"  {name:>7}  " + "".join(f"{value:>9}" for value in matrix[index]))

counts = np.bincount(pred_4, minlength=4)
print("  Predicted counts: " + ", ".join(f"{n}={c}" for n, c in zip(CLASS_NAMES, counts)))

# Per-label metrics
print("\n  Per-label metrics:")
for i, name in enumerate(ML_LABEL_NAMES):
    pred_binary = (test_pred[:, i] >= final_thresholds[i]).astype(int)
    true_binary = (test_true[:, i] >= 0.5).astype(int)
    p = precision_score(true_binary, pred_binary, zero_division=0)
    r = recall_score(true_binary, pred_binary, zero_division=0)
    f = f1_score(true_binary, pred_binary, zero_division=0)
    print(f"    {name}: precision={p:.3f} recall={r:.3f} f1={f:.3f}")

# Exact match accuracy (both labels correct)
exact_match = np.all((test_pred >= np.array(final_thresholds)) == (test_true >= 0.5), axis=1).mean()
print(f"\n  Exact-match accuracy: {exact_match:.4f}")

# 6. Compare with 4-class model
print(f"\n{'='*60}")
print("COMPARISON WITH 4-CLASS MODEL (respi_sense_model.h5)")
print(f"{'='*60}")
print("  4-class model: accuracy=0.5200, macro_f1=0.5203")
print("  4-class model: both=0.490, crackle=0.485, normal=0.557, wheeze=0.549")
print(f"  Multi-label (tuned): accuracy={accuracy:.4f}, macro_f1={macro_f1:.4f}")
print(f"  Multi-label (tuned): both={per_class_f1[0]:.3f}, crackle={per_class_f1[1]:.3f}, normal={per_class_f1[2]:.3f}, wheeze={per_class_f1[3]:.3f}")

# Save results
import json
results = {
    "thresholds": {"crackle": float(final_thresholds[0]), "wheeze": float(final_thresholds[1])},
    "test_accuracy": float(accuracy),
    "test_macro_f1": float(macro_f1),
    "per_class_f1": {name: float(score) for name, score in zip(CLASS_NAMES, per_class_f1)},
    "exact_match": float(exact_match),
}
with open("threshold_tuning_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nResults saved to threshold_tuning_results.json")
