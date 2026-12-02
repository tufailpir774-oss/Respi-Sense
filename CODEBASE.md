# Respi-Sense Codebase Structure

Respiratory monitoring system: Flask dashboard, respiratory-sound spectrogram pipeline,
MobileNetV2 classifier, and an ESP32 telemetry bridge.

## Directory Structure

```
RASPI/
├── run_server.py                  Flask API + dashboard host
├── data_pipeline.py               Shared dataset/split/preprocessing (single source of truth)
├── process_audio.py               Kaggle audio -> spectrogram PNGs
├── generate_vitals.py             Spectrogram labels -> synthetic vitals CSV
├── train_model.py                 MobileNetV2 training + metrics
├── esp32/
│   ├── esp32_sensor.ino           Device firmware
│   └── config.h                   WiFi, server URL, pin map
├── tools/
│   ├── simulate_esp32.py          Hardware-free ESP32 telemetry simulator
│   ├── verify_pipeline.py         HTTP surface smoke test
│   ├── evaluate_model.py          Held-out metrics + confusion matrix
│   └── audit_dataset.py           Dataset audit: distribution, leakage, image stats
├── templates/
│   └── index.html                 Clinical dashboard (Tailwind + Chart.js)
├── datasets/                      Spectrogram PNGs: both/ crackle/ normal/ wheeze/
├── respi_sense_model.h5           Trained classifier
├── patient_vitals_dataset.csv     Synthetic vitals (6898 rows)
├── requirement.txt
└── venv/                          Python 3.13 virtual environment
```

## Data Flow

```
Kaggle audio
    └─> process_audio.py ──> datasets/*.png
                                  ├─> generate_vitals.py ──> patient_vitals_dataset.csv
                                  └─> train_model.py ──> respi_sense_model.h5

ESP32 sensors ──HTTP POST──> run_server.py :5000
                                  ├─> /api/telemetry  (store vitals)
                                  └─> /api/predict    (classify spectrogram upload)
                                          │
                              GET /api/stream ──> index.html (1s polling)
```

The dashboard reads `/api/stream` every second. When no device has posted within
`DEVICE_TIMEOUT` seconds the server falls back to a simulated signal.

## ML Design

### Why `data_pipeline.py` exists
Training and serving must transform images identically or predictions silently degrade.
`spectrogram_array()` is the single inference-side transform; `run_server.py` imports it
rather than reimplementing resize/scale logic. Class order, image size, and model path all
live there too.

### Splits are patient-disjoint
Filenames encode patient (`101_1b1_Al_sc_Meditron_0.png`). The dataset has 126 patients,
and 188 of 256 recordings contribute cycles to more than one class folder. A random
per-image split therefore puts near-duplicate breath cycles from the same patient on both
sides, which inflates accuracy and hides real errors.

`split_records()` uses `StratifiedGroupKFold` on patient id and raises if any patient
appears in two splits:

- fold 0 -> **test** (reported metrics only)
- fold 1 -> **validation** (early stopping and hyperparameter choice)
- folds 2-4 -> **training**

### Class order
`CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]` matches the sorted class-folder
order that the training generator uses. Changing folder names changes this order.

### Class weighting
`compute_class_weights(strength)` returns `balanced ** strength`, renormalised to mean 1.
Strength 1.0 is fully balanced; lower values soften the push toward rare classes, which
matters because `both` and `wheeze` are visually close to `normal`.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/stream` | Current telemetry + event history |
| POST | `/api/telemetry` | Ingest device readings |
| GET | `/api/status` | Device connectivity, last post age, model state |
| POST | `/api/predict` | Classify a spectrogram upload (field name `image`) |

### Telemetry contract

`POST /api/telemetry` accepts a partial payload. Unknown fields and wrong types are
rejected; only recognised fields are applied, and the response lists what was stored.

```json
{
  "device_id": "esp32-01",
  "vitals":       { "heart_rate": 78, "spo2": 97 },
  "mechanics":    { "chest_expansion": 410, "piezo_vibration": 15 },
  "environment":  { "air_quality_ppm": 45, "temperature": 24.5, "humidity": 55.0 },
  "posture":      { "position": "Supine (Back)", "risk": "Moderate" },
  "diagnostics":  { "cough_profile": "Wet/Productive", "obstruction_index": 0.2, "trigger_warning": "Airway Clear" }
}
```

Response: `{"status": "ok", "applied": ["vitals.heart_rate", ...]}`

## ESP32 Firmware

`esp32/config.h` holds all settings: `WIFI_SSID`, `WIFI_PASSWORD`, `SERVER_URL`,
`POST_INTERVAL_MS`, and pin assignments.

| Signal | Sensor | Pin |
|---|---|---|
| `heart_rate`, `spo2` | MAX30102 (I2C `0x57`) | SDA 21 / SCL 22 |
| `chest_expansion` | FSR 4028 on chest strap | GPIO34 |
| `piezo_vibration` | Piezo / LDT element | GPIO35 |
| `air_quality_ppm` | MQ-135 | GPIO36 |
| `temperature`, `humidity` | DHT22 | GPIO4 |
| `posture.position` | MPU-6050 (I2C `0x68`) | SDA 21 / SCL 22 |

GPIO34-36 are input-only, which suits the analog sensors.

Optional sensor libraries are gated with `__has_include`, so the sketch compiles with any
subset installed. Install via Arduino Library Manager: `ArduinoJson`, `Adafruit MAX30102`,
`DHT sensor library`, `Adafruit MPU6050`, `Adafruit BusIO`.

`POST_INTERVAL_MS` of 1000 matches the dashboard's polling rate.

## Running

```powershell
.\venv\Scripts\pip.exe install -r requirement.txt
.\venv\Scripts\python.exe run_server.py
```

Dashboard: `http://127.0.0.1:5000` (LAN: `http://<host-ip>:5000`)

`FLASK_DEBUG=1` enables the reloader. Debug is off by default.

### One-time steps

```powershell
.\venv\Scripts\python.exe process_audio.py      # requires Kaggle credentials
.\venv\Scripts\python.exe generate_vitals.py
.\venv\Scripts\python.exe train_model.py
```

### Training options

`train_model.py` takes flags for the tuned values:

```powershell
.\venv\Scripts\python.exe train_model.py --class-weight-strength 1.0 --fine-tune-layers 30 --dropout 0.3
.\venv\Scripts\python.exe train_model.py --no-save --quiet        # metrics only, no checkpoint
.\venv\Scripts\python.exe train_model.py --cv-folds 5 --save-folds --cv-only   # grouped CV, honest estimate
.\venv\Scripts\python.exe train_model.py --train-all --cv-epochs 10 --save   # deploy checkpoint
```

`--save-folds` writes `fold_models\fold_1.h5` ... `fold_5.h5`. Each fold model is written
only after it has been scored on patients it never saw, so saving cannot influence the
reported metric. `--cv-only` stops after cross-validation; without it the held-out split
also trains, which roughly doubles the runtime.

Averaging all five fold models yields **no honest score**: every fold model trained on the
other folds, so each has already seen the patients of every other fold. Measuring the
ensemble requires nested cross-validation. The CV mean is the only unbiased estimate.

## Measured performance

All numbers below are patient-disjoint. The honest ceiling is set by having only 126
patients, not by label noise (see below).

| Estimate | Accuracy | Macro F1 |
|---|---|---|
| 5-fold grouped CV (10 epochs/fold) | 0.4411 +/- 0.0344 | 0.3203 |
| Single held-out test, run A | 0.4468 | 0.3143 |
| Single held-out test, run B | 0.2960 | 0.2335 |

Per-class F1 under grouped CV: `both` 0.189, `crackle` 0.330, `normal` 0.573, `wheeze` 0.189.

Fold-to-fold standard deviation is 0.03-0.09 depending on the run, so a single split can
swing by ~10 points. Treat 0.30-0.45 accuracy as the honest range and do not quote a
single higher number.

`tools\evaluate_model.py` scores whatever checkpoint is on disk. When the checkpoint was
built with `--train-all`, that score is in-sample and optimistic (the current checkpoint
reports 0.55 accuracy because it memorised the test fold) — use it only to confirm all
four classes are still predicted, never as a performance claim.

### Why the score is capped

`tools\audit_dataset.py` shows 188 of 256 recording groups appear under more than one class
folder, and 28 of 126 patients appear in all four. This is a genuine risk for a random
split: the same patient on both sides of the split inflates the score, which is what
produced the original 0.54 figure.

It is **not**, however, duplicate-image label noise. Verified directly:

- Zero byte-identical images exist under the same recording group with different labels.
- Crops from one recording group differ substantially (mean abs pixel distance ~0.05),
  whether or not they share a label.

Each file is a distinct time window, so differing labels usually mean the window genuinely
contained a different sound. A recording spanning `crackle` and `wheeze` is also
physiologically real. The real limits are therefore:

- Only 126 patients, so a grouped-CV fold trains on ~100 patients. Fold-to-fold standard
  deviation is 0.09.
- `both` is not a recording-level class: **zero** recordings have `both` as their only
  label. It only ever co-occurs with another class, which is why its F1 stays near 0.18.
- Multi-label audio forced into a single label per crop leaves an irreducible error floor.

So the dataset is usable but small. Do not dedupe or majority-vote it: majority voting is
arbitrary here, because all 188 conflicting groups tie between their top two classes, and
it collapses `both` to a single recording.

## Diagnostics

| Command | Purpose |
|---|---|
| `tools\audit_dataset.py` | Class distribution, image stats, recording overlap |
| `tools\verify_pipeline.py` | HTTP smoke test (dashboard, ingest, prediction, validation) |
| `tools\evaluate_model.py` | Held-out precision/recall/F1, confusion matrix |
| `tools\simulate_esp32.py` | Synthetic device telemetry |

```powershell
.\venv\Scripts\python.exe tools\audit_dataset.py
.\venv\Scripts\python.exe tools\verify_pipeline.py
.\venv\Scripts\python.exe tools\evaluate_model.py
.\venv\Scripts\python.exe tools\evaluate_model.py --server http://127.0.0.1:5000
.\venv\Scripts\python.exe tools\simulate_esp32.py --strain
```

`evaluate_model.py` and `verify_pipeline.py` default to the same patient-disjoint test
fold the trainer reports, so numbers are comparable. `--server` routes predictions through
the live endpoint to confirm the deployed path matches.

## Port Conflicts

Windows permits two processes to bind `0.0.0.0:5000`, and a stale server will keep serving
old code after an edit. If behaviour looks stale, check what holds the port and kill it:

```powershell
netstat -ano
taskkill /F /PID <pid> /T
```

## Hardware Prerequisites

1. ESP32 and host PC on the same subnet.
2. Windows Firewall inbound rule (run once as administrator):
   ```powershell
   New-NetFirewallRule -DisplayName "Flask5000" -Direction Inbound -LocalPort 5000 -Protocol TCP -Action Allow
   ```
3. Set `SERVER_URL` in `esp32/config.h` to the host's LAN address.