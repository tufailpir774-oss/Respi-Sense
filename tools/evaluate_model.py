import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline import (  # noqa: E402
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_CLASSES,
    discover_records,
    spectrogram_array,
    split_records,
)

SEED = 42


def evaluate_local(model_path, seed=SEED, limit_per_class=0):
    import tensorflow as tf

    records = discover_records()
    _, _, test_indices = split_records(records, seed=seed)

    model = tf.keras.models.load_model(model_path, compile=False)
    print(f"model input shape: {model.input_shape}")

    images = []
    labels = []
    for record_index in test_indices:
        path, class_index, patient = records[record_index]
        with Image.open(path) as handle:
            array = np.asarray(handle.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR), dtype="float32")
        images.append(array / 255.0)
        labels.append(class_index)

    labels = np.array(labels)
    predictions = model.predict(np.stack(images), verbose=0).argmax(axis=1)
    return labels, predictions


def evaluate_http(server, seed=SEED, limit_per_class=0):
    records = discover_records()
    _, _, test_indices = split_records(records, seed=seed)

    labels = []
    predictions = []
    for record_index in test_indices:
        path, class_index, _ = records[record_index]
        body, boundary = encode_image(path)
        request = Request(
            f"{server.rstrip('/')}/api/predict",
            data=body,
            method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                predictions.append(json.loads(response.read().decode("utf-8"))["label"])
        except HTTPError as error:
            raise SystemExit(f"prediction failed for {path.name}: HTTP {error.code}")
        labels.append(CLASS_NAMES[class_index])

    return np.array([CLASS_NAMES.index(label) for label in labels]), np.array(
        [CLASS_NAMES.index(label) for label in predictions]
    )


def encode_image(path):
    boundary = "----RespiSenseBoundary"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8")
    return b"".join([header, Path(path).read_bytes(), f"\r\n--{boundary}--\r\n".encode("utf-8")]), boundary


def report(labels, predictions, title):
    accuracy = float((predictions == labels).mean())
    per_class = f1_score(labels, predictions, average=None, labels=range(NUM_CLASSES), zero_division=0)
    macro_f1 = float(np.mean(per_class))

    print(f"\n{title}")
    print(f"  samples={len(labels)}  accuracy={accuracy:.4f}  macro_f1={macro_f1:.4f}")
    print(classification_report(labels, predictions, target_names=CLASS_NAMES, digits=3, zero_division=0))

    matrix = confusion_matrix(labels, predictions, labels=range(NUM_CLASSES))
    print("confusion matrix (rows = truth, columns = prediction)")
    print(" " * 9 + "".join(f"{name:>9}" for name in CLASS_NAMES))
    for index, name in enumerate(CLASS_NAMES):
        print(f"  {name:>7}  " + "".join(f"{value:>9}" for value in matrix[index]))

    counts = np.bincount(predictions, minlength=NUM_CLASSES)
    print("predicted counts: " + ", ".join(f"{name}={count}" for name, count in zip(CLASS_NAMES, counts)))

    never = [name for name, count in zip(CLASS_NAMES, counts) if count == 0]
    print("every class predicted" if not never else f"NEVER PREDICTED: {never}")
    return accuracy, macro_f1


def main():
    parser = argparse.ArgumentParser(description="Evaluate the respiratory classifier")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--server", default=None, help="Evaluate through /api/predict instead of loading the model")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if args.server:
        labels, predictions = evaluate_http(args.server, seed=args.seed)
        report(labels, predictions, f"VIA HTTP {args.server} (patient-disjoint test fold)")
    else:
        if not Path(args.model).exists():
            raise SystemExit(f"{args.model} not found; run train_model.py first")
        labels, predictions = evaluate_local(args.model, seed=args.seed)
        report(labels, predictions, "LOCAL MODEL (patient-disjoint test fold)")


if __name__ == "__main__":
    main()