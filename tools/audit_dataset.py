import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"
CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]

# 101_1b1_Al_sc_Meditron_0.png -> recording "101_1b1_Al_sc_Meditron"
PATIENT = 0
RECORDING = 1


def recording_id(name):
    parts = name.split("_")
    return "_".join(parts[:RECORDING + 1])


def patient_id(name):
    return name.split("_")[PATIENT]


def summarise_images(paths, sample_size, rng):
    sizes = Counter()
    modes = Counter()
    blank = 0
    content_spread = []

    for path in paths:
        with Image.open(path) as image:
            sizes[image.size] += 1
            modes[image.mode] += 1

    sample = rng.sample(paths, min(sample_size, len(paths)))
    for path in sample:
        with Image.open(path) as image:
            array = np.asarray(image.convert("L"), dtype="float32") / 255.0
        content_spread.append((array > 0.5).mean())
        if array.std() < 0.02:
            blank += 1

    return sizes, modes, blank, content_spread


def main():
    parser = argparse.ArgumentParser(description="Audit the spectrogram dataset")
    parser.add_argument("--sample", type=int, default=200, help="Images to inspect per class")
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    per_class = {name: sorted((DATASET_DIR / name).glob("*.png")) for name in CLASS_NAMES}

    print("class distribution")
    total = sum(len(paths) for paths in per_class.values())
    for name in CLASS_NAMES:
        count = len(per_class[name])
        share = count / total * 100 if total else 0
        print(f"  {name:>7}: {count:>5} files  ({share:4.1f}%)")
    print(f"  {'total':>7}: {total:>5} files")

    print("\nimage properties")
    for name in CLASS_NAMES:
        sizes, modes, blank, spread = summarise_images(per_class[name], args.sample, rng)
        mean_fill = np.mean(spread) if spread else 0.0
        print(f"  {name:>7}: sizes={dict(list(sizes.items())[:4])} modes={dict(modes)} "
              f"low_variance={blank}/{len(spread)} mean_fg={mean_fill:.3f}")

    print("\nrecording overlap across class folders (data leakage risk)")
    recordings = {name: {recording_id(p.name) for p in paths} for name, paths in per_class.items()}
    for name in CLASS_NAMES:
        print(f"  {name:>7}: {len(recordings[name]):>4} unique recordings")

    multi = defaultdict(list)
    for name in CLASS_NAMES:
        for recording in recordings[name]:
            multi[recording].append(name)

    shared = {recording: classes for recording, classes in multi.items() if len(classes) > 1}
    print(f"  recordings appearing in >1 class folder: {len(shared)} of {len(multi)}")
    for recording in list(shared)[:5]:
        print(f"    {recording}: {shared[recording]}")

    patients = {name: {patient_id(p.name) for p in paths} for name, paths in per_class.items()}
    overlap = set.intersection(*patients.values()) if patients else set()
    print(f"  patients present in all 4 class folders: {len(overlap)}")


if __name__ == "__main__":
    main()