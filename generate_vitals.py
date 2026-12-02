import os
import random
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "datasets"
OUTPUT_CSV = BASE_DIR / "patient_vitals_dataset.csv"

CLASSES = ["normal", "crackle", "wheeze", "both"]

VITALS_RANGES = {
    "normal": {
        "heart_rate": (60, 85),
        "spo2": (96, 100),
        "flex_expansion": (380, 420),
        "piezo_vibration": (5, 15),
    },
    "crackle": {
        "heart_rate": (80, 110),
        "spo2": (90, 95),
        "flex_expansion": (350, 400),
        "piezo_vibration": (40, 80),
    },
    "wheeze": {
        "heart_rate": (90, 120),
        "spo2": (88, 94),
        "flex_expansion": (450, 550),
        "piezo_vibration": (10, 25),
    },
    "both": {
        "heart_rate": (100, 130),
        "spo2": (85, 92),
        "flex_expansion": (450, 600),
        "piezo_vibration": (50, 90),
    },
}

COLUMNS = [
    "image_filename",
    "heart_rate",
    "spo2",
    "flex_expansion",
    "piezo_vibration",
    "label",
]


def build_record(class_name, image_name):
    ranges = VITALS_RANGES[class_name]
    return {
        "image_filename": f"{class_name}/{image_name}",
        "heart_rate": random.randint(*ranges["heart_rate"]),
        "spo2": random.randint(*ranges["spo2"]),
        "flex_expansion": random.randint(*ranges["flex_expansion"]),
        "piezo_vibration": random.randint(*ranges["piezo_vibration"]),
        "label": class_name,
    }


def main():
    records = []

    for class_name in CLASSES:
        class_dir = DATASET_DIR / class_name
        if not class_dir.exists():
            print(f"skipping missing class folder {class_dir}")
            continue

        for image_name in sorted(os.listdir(class_dir)):
            if image_name.endswith(".png"):
                records.append(build_record(class_name, image_name))

    frame = pd.DataFrame(records, columns=COLUMNS)
    frame.to_csv(OUTPUT_CSV, index=False)
    print(f"wrote {len(frame)} records to {OUTPUT_CSV.name}")


if __name__ == "__main__":
    main()