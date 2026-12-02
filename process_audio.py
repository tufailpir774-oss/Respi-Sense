import os
import warnings
from pathlib import Path

import kagglehub
import librosa
import librosa.display
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "datasets"
SAMPLE_RATE = 22050
N_MELS = 128
PROGRESS_EVERY = 200

CLASSES = ["normal", "crackle", "wheeze", "both"]
ANNOTATION_COLUMNS = ["start", "end", "crackle", "wheeze"]


def label_folder(crackle, wheeze):
    if crackle and wheeze:
        return "both"
    if crackle:
        return "crackle"
    if wheeze:
        return "wheeze"
    return "normal"


def render_spectrogram(wav_path, start, end):
    samples, sample_rate = librosa.load(
        wav_path,
        sr=SAMPLE_RATE,
        offset=float(start),
        duration=float(end) - float(start),
    )
    mel = librosa.feature.melspectrogram(y=samples, sr=sample_rate, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    figure = plt.figure(figsize=(2, 2))
    librosa.display.specshow(mel_db, sr=sample_rate)
    plt.axis("off")
    return figure


def main():
    for class_name in CLASSES:
        os.makedirs(OUTPUT_DIR / class_name, exist_ok=True)

    print("downloading respiratory sound database from Kaggle")
    dataset_root = kagglehub.dataset_download("vbookshelf/respiratory-sound-database")
    audio_dir = (
        Path(dataset_root)
        / "Respiratory_Sound_Database"
        / "Respiratory_Sound_Database"
        / "audio_and_txt_files"
    )
    print(f"audio files at {audio_dir}")

    annotations = sorted(audio_dir.glob("*.txt"))
    generated = 0
    failures = 0

    for annotation_path in annotations:
        wav_path = annotation_path.with_suffix(".wav")
        if not wav_path.exists():
            continue

        cycles = pd.read_csv(
            annotation_path,
            sep="\t",
            header=None,
            names=ANNOTATION_COLUMNS,
        )

        for index, cycle in cycles.iterrows():
            folder = label_folder(int(cycle["crackle"]), int(cycle["wheeze"]))
            target = OUTPUT_DIR / folder / f"{annotation_path.stem}_{index}.png"

            try:
                figure = render_spectrogram(wav_path, cycle["start"], cycle["end"])
                figure.savefig(target, bbox_inches="tight", pad_inches=0)
                plt.close(figure)
                generated += 1
            except Exception as exc:
                failures += 1
                print(f"failed on {target.name}: {exc}")

            if generated and generated % PROGRESS_EVERY == 0:
                print(f"generated {generated} spectrograms")

    print(f"done: {generated} spectrograms written to {OUTPUT_DIR}, {failures} failures")


if __name__ == "__main__":
    main()