"""Zero-shot cross-dataset evaluation of the production model on SPRSound.

This script evaluates the existing production model (respi_sense_model.h5)
on the SPRSound inter-subject test set WITHOUT training or fine-tuning.

Results are labeled as zero-shot cross-dataset evaluation, NOT clinical validation.

IMPORTANT LIMITATIONS:
- SPRSound audio is 8kHz (Nyquist 4kHz) vs ICBHI 22.05kHz (Nyquist 11.025kHz).
  Resampling to 22.05kHz does NOT add information. High-frequency features
  present in ICBHI spectrograms are absent in SPRSound spectrograms.
- Event-level granularity vs cycle-level: Model was trained on ICBHI cycles
  (fixed respiratory cycles). SPRSound events are variable-length segments.
- Pediatric vs adult population: significant domain shift expected.
- Single recording device (Yunting II) vs ICBHI's 4 devices.
"""

import json
import os
import sys
import io
import gc
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa.display
from PIL import Image

# TensorFlow import
import tensorflow as tf

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "respi_sense_model.h5"
SPR_BASE = Path(r"D:\RespiSense_Data\SPRSound-main\SPRSound-main\BioCAS2022")
INTER_TEST_JSON = SPR_BASE / "test2022_json" / "inter_test_json"
INTER_TEST_WAV = SPR_BASE / "test2022_wav"

# Preprocessing constants (must match ICBHI exactly)
SAMPLE_RATE = 22050
N_MELS = 128
IMAGE_SIZE = (224, 224)
FIGURE_SIZE = (2, 2)

# Class order must match model output
CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]

# SPRSound event type → ICBHI class index
EVENT_TO_CLASS = {
    "Normal": 2,           # normal
    "Fine Crackle": 1,     # crackle
    "Coarse Crackle": 1,   # crackle
    "Wheeze": 3,           # wheeze
    "Wheeze+Crackle": 0,   # both
}

# Unsupported labels (no ICBHI equivalent)
UNSUPPORTED_LABELS = {"Rhonchi", "Stridor"}

# Memory-safe batch size for prediction
PREDICT_BATCH_SIZE = 4


def render_spectrogram_to_array(wav_path, start_s, end_s):
    """Generate a 224x224 RGB spectrogram array from an audio segment.

    Matches process_audio.py::render_spectrogram exactly.
    Returns None on failure.
    """
    try:
        samples, sr = librosa.load(
            wav_path,
            sr=SAMPLE_RATE,
            offset=float(start_s),
            duration=float(end_s) - float(start_s),
        )

        if len(samples) == 0:
            return None

        if len(samples) < 512:
            return None

        mel = librosa.feature.melspectrogram(y=samples, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        figure = plt.figure(figsize=FIGURE_SIZE)
        librosa.display.specshow(mel_db, sr=sr)
        plt.axis("off")

        buf = io.BytesIO()
        figure.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(figure)
        buf.seek(0)

        with Image.open(buf) as handle:
            image = handle.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
            array = np.asarray(image, dtype="float32")

        # Free intermediate resources
        del samples, mel, mel_db, buf, image
        gc.collect()

        return array / 255.0

    except Exception as e:
        print(f"  [WARN] Failed to render spectrogram for {wav_path}: {e}")
        return None


def verify_event_boundaries(json_data, wav_path, sr):
    """Verify event boundaries against audio duration.

    Returns list of (start_s, end_s, event_type) for valid events.
    """
    valid_events = []
    try:
        y, _ = librosa.load(wav_path, sr=sr)
        audio_duration = len(y) / sr
        del y
    except Exception:
        return valid_events

    for ev in (json_data.get("event_annotation") or []):
        try:
            start_ms = float(ev["start"])
            end_ms = float(ev["end"])
            event_type = ev.get("type", "")
        except (KeyError, ValueError, TypeError):
            continue

        start_s = start_ms / 1000.0
        end_s = end_ms / 1000.0

        if start_s < 0 or end_s <= start_s:
            continue
        if end_s > audio_duration + 0.1:
            continue
        if end_s - start_s < 0.1:
            continue

        valid_events.append((start_s, end_s, event_type))

    return valid_events


def main():
    print("=" * 70)
    print("ZERO-SHOT CROSS-DATASET EVALUATION")
    print("Model: respi_sense_model.h5 (ICBHI-trained, no fine-tuning)")
    print("Test set: SPRSound inter-subject (official, held-out)")
    print("NOT clinical validation")
    print("=" * 70)

    if not MODEL_PATH.exists():
        print(f"ERROR: Model not found at {MODEL_PATH}")
        sys.exit(1)
    if not INTER_TEST_JSON.exists():
        print(f"ERROR: Inter-test JSON dir not found at {INTER_TEST_JSON}")
        sys.exit(1)
    if not INTER_TEST_WAV.exists():
        print(f"ERROR: Inter-test WAV dir not found at {INTER_TEST_WAV}")
        sys.exit(1)

    print("\nLoading model...")
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    print(f"  Input shape: {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")
    print(f"  Classes: {CLASS_NAMES}")

    assert model.output_shape[-1] == len(CLASS_NAMES), \
        f"Model output {model.output_shape[-1]} != {len(CLASS_NAMES)} classes"

    json_files = sorted(INTER_TEST_JSON.glob("*.json"))
    print(f"\nFound {len(json_files)} inter-subject test JSON files")

    # First pass: collect lightweight event metadata (no images)
    # Each entry: (wav_path, start_s, end_s, class_idx, patient_id, event_type, record_name)
    event_queue = []
    excluded_counts = Counter()
    excluded_reasons = Counter()
    patients_evaluated = set()
    audio_failures = 0
    invalid_annotations = 0

    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            invalid_annotations += 1
            excluded_reasons[f"invalid_json"] += 1
            continue

        record_label = data.get("record_annotation", "")
        if record_label == "Poor Quality":
            excluded_counts["Poor Quality recording"] += 1
            continue

        fname = jf.stem
        patient_id = fname.split("_")[0]
        patients_evaluated.add(patient_id)

        wav_path = INTER_TEST_WAV / f"{fname}.wav"
        if not wav_path.exists():
            audio_failures += 1
            excluded_reasons["missing_wav"] += 1
            continue

        valid_events = verify_event_boundaries(data, str(wav_path), SAMPLE_RATE)

        for start_s, end_s, event_type in valid_events:
            if event_type in UNSUPPORTED_LABELS:
                excluded_counts[event_type] += 1
                continue

            if event_type not in EVENT_TO_CLASS:
                excluded_counts[f"unknown_type: {event_type}"] += 1
                continue

            class_idx = EVENT_TO_CLASS[event_type]
            event_queue.append({
                "wav_path": str(wav_path),
                "start_s": start_s,
                "end_s": end_s,
                "class_idx": class_idx,
                "patient_id": patient_id,
                "event_type": event_type,
                "record_name": fname,
            })

    print(f"\n--- Data Summary ---")
    print(f"  Total events queued: {len(event_queue)}")
    print(f"  Excluded (Poor Quality): {excluded_counts.get('Poor Quality recording', 0)}")
    for label, count in sorted(excluded_counts.items()):
        if label != "Poor Quality recording":
            print(f"  Excluded ({label}): {count}")
    print(f"  Audio loading failures: {audio_failures}")
    print(f"  Invalid annotations: {invalid_annotations}")
    print(f"  Evaluated patients: {len(patients_evaluated)}")

    # Ground truth class distribution
    print(f"\n--- Ground Truth Class Distribution ---")
    gt_counts = Counter(e["class_idx"] for e in event_queue)
    for idx, name in enumerate(CLASS_NAMES):
        count = gt_counts.get(idx, 0)
        print(f"  {name}: {count} ({count/len(event_queue)*100:.1f}%)")

    # Second pass: process in small batches, predict, store only (true, pred)
    print(f"\nRunning model prediction (batch_size={PREDICT_BATCH_SIZE})...")
    true_labels = []
    pred_labels = []
    render_failures = 0
    processed = 0

    # Process in chunks to avoid memory buildup
    chunk_size = PREDICT_BATCH_SIZE * 4  # process 16 events at a time
    for chunk_start in range(0, len(event_queue), chunk_size):
        chunk = event_queue[chunk_start:chunk_start + chunk_size]
        chunk_images = []
        chunk_true = []

        for ev in chunk:
            arr = render_spectrogram_to_array(ev["wav_path"], ev["start_s"], ev["end_s"])
            if arr is None:
                render_failures += 1
                continue
            chunk_images.append(arr)
            chunk_true.append(ev["class_idx"])

        if not chunk_images:
            continue

        batch_array = np.stack(chunk_images, axis=0)
        batch_preds = model.predict(batch_array, batch_size=PREDICT_BATCH_SIZE, verbose=0)
        batch_pred_classes = np.argmax(batch_preds, axis=1)

        true_labels.extend(chunk_true)
        pred_labels.extend(batch_pred_classes.tolist())

        processed += len(chunk_images)

        # Free memory
        del chunk_images, batch_array, batch_preds, batch_pred_classes
        gc.collect()

        print(f"  Processed {processed}/{len(event_queue)} events", end="\r")

    print(f"\n  Total predicted: {len(true_labels)}")
    print(f"  Render failures: {render_failures}")

    if len(true_labels) == 0:
        print("\nERROR: No valid spectrograms generated. Cannot evaluate.")
        sys.exit(1)

    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    # Compute metrics
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
        confusion_matrix,
    )

    accuracy = accuracy_score(true_labels, pred_labels)
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", zero_division=0)
    per_class_precision = precision_score(true_labels, pred_labels, average=None, zero_division=0)
    per_class_recall = recall_score(true_labels, pred_labels, average=None, zero_division=0)
    per_class_f1 = f1_score(true_labels, pred_labels, average=None, zero_division=0)
    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(len(CLASS_NAMES))))

    print("\n" + "=" * 70)
    print("RESULTS: Zero-Shot Cross-Dataset Evaluation")
    print("Model: ICBHI-trained (no fine-tuning)")
    print("Test: SPRSound inter-subject (held-out)")
    print("=" * 70)

    print(f"\n  Accuracy:  {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"  Macro F1:  {macro_f1:.4f}")

    print(f"\n--- Per-Class Metrics ---")
    print(f"  {'Class':<12} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    for idx, name in enumerate(CLASS_NAMES):
        support = int(np.sum(true_labels == idx))
        print(f"  {name:<12} {per_class_precision[idx]:>10.4f} {per_class_recall[idx]:>10.4f} {per_class_f1[idx]:>10.4f} {support:>10}")

    print(f"\n--- Confusion Matrix ---")
    print(f"  {'':>12}" + "".join(f"{n:>10}" for n in CLASS_NAMES))
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {name:<12}" + "".join(f"{cm[idx][j]:>10}" for j in range(len(CLASS_NAMES))))

    print(f"\n--- Evaluated Patients ({len(patients_evaluated)}) ---")
    print(f"  {sorted(patients_evaluated)}")

    print(f"\n--- Excluded Summary ---")
    print(f"  Poor Quality recordings: {excluded_counts.get('Poor Quality recording', 0)}")
    for label, count in sorted(excluded_counts.items()):
        if label != "Poor Quality recording":
            print(f"  {label}: {count}")
    print(f"  Audio loading failures: {audio_failures}")
    print(f"  Spectrogram render failures: {render_failures}")
    print(f"  Invalid JSON annotations: {invalid_annotations}")

    print("\n" + "=" * 70)
    print("DISCLAIMER: These results are from zero-shot cross-dataset evaluation.")
    print("The model was trained on ICBHI (adult population, 22.05kHz, 4 devices).")
    print("SPRSound uses pediatric population, 8kHz audio, single device.")
    print("Results do NOT constitute clinical validation.")
    print("=" * 70)


if __name__ == "__main__":
    main()