# Respi-Sense: Edge AI-Based Lung Health Profiler

A prototype respiratory-monitoring system that combines a low-cost ESP32 sensor node, a
Flask dashboard, and a MobileNetV2 classifier trained on respiratory-sound spectrograms.
The dashboard fuses device telemetry with sound-based classification to present a single
view of breathing rate, oxygen saturation, chest mechanics, and respiratory sound class.

> **Status: research prototype.** This project is **not** a medical device, has **not**
> been clinically validated, and is **not** intended for medical diagnosis or treatment.
> See [Limitations](#limitations).

---

## 1. Project Overview

Respi-Sense explores whether inexpensive, commodity hardware can capture a useful picture
of lung health at the edge. An ESP32 reads a pulse-oximeter, a chest-expansion strap, a
piezo vibration element, and an ECG front end, then posts readings over Wi-Fi to a local
Flask server. In parallel, a spectrogram-based classifier labels respiratory sound as
**Normal**, **Crackle**, **Wheeze**, or **Both**.

The dashboard polls the server once per second and renders vitals, mechanics, posture, and
the current sound classification. When no physical device has checked in recently, the
server **falls back to a clearly simulated signal** so the UI remains explorable without
hardware (see [Data provenance](#data-provenance-simulated-vs-measured)).

---

## 2. Problem Statement and Objectives

Respiratory conditions such as asthma, COPD, and pneumonia are often first suspected from
breathing sounds and basic vitals, yet auscultation requires a clinician and dedicated
equipment. The objectives of this project are:

- To prototype a **low-cost, always-on** respiratory monitoring node built from an ESP32
  and off-the-shelf sensors.
- To explore **edge-friendly sound classification** using spectrogram images and a compact
  convolutional network.
- To provide a **single local dashboard** that presents vitals, mechanics, and sound class
  together, without any cloud dependency.
- To document an honest, reproducible evaluation methodology rather than a single
  optimistic accuracy figure.

---

## 3. System Architecture

```
 MAX30102 (I2C) ─┐
 AD8232  (ADC)  ─┤
 FSR strap (ADC)─┼─> ESP32 ──HTTP POST /api/telemetry──> Flask server (run_server.py)
 Piezo   (ADC)  ─┤                                            │  ├─> /api/stream  (1 s poll)
 MQ-135  (ADC)  ─┤                                            │  └─> /api/predict (image)
 DHT22   (1-Wire)┤                                            v
 MPU6050 (I2C)  ─┘                                     templates/index.html
                                                              │
 Kaggle audio ─> process_audio.py ─> spectrogram PNGs ─> train_model.py
                                                              │
                                                    respi_sense_model.h5
```

Key design points:

- **Single source of truth for transforms.** `data_pipeline.py` defines the class order,
  image size, and the inference-time `spectrogram_array()` transform. The server imports
  it instead of reimplementing resize/scale logic, so training and serving cannot drift.
- **Patient-disjoint splits.** `StratifiedGroupKFold` on patient id keeps the same patient
  out of both training and test folds, avoiding inflated scores from near-duplicate breath
  cycles.
- **Local-only.** No data leaves the machine; the ESP32 posts to a LAN address and the
  dashboard is served from `127.0.0.1`.

### API surface

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Dashboard |
| GET | `/api/stream` | Current telemetry + event history |
| POST | `/api/telemetry` | Ingest device readings |
| GET | `/api/status` | Device connectivity, last-post age, model state |
| POST | `/api/predict` | Classify a spectrogram upload (field name `image`) |

---

## 4. Hardware Components

| Component | Role | Interface / Pin |
|---|---|---|
| **ESP32** dev board | Sensor hub, Wi-Fi telemetry | — |
| **MAX30102** | Heart rate and SpO2 | I2C `0x57`, SDA 21 / SCL 22 |
| **AD8232** | ECG front end (analog waveform) | ADC1 GPIO32 |
| FSR 4028 chest strap | Chest expansion | ADC1 GPIO34 |
| Piezo / LDT element | Vibration / breathing effort | ADC1 GPIO35 |
| MQ-135 | Air quality (CO₂ / particulates proxy) | ADC1 GPIO36 |
| DHT22 | Temperature and humidity | GPIO4 |
| MPU6050 | Posture / orientation | I2C `0x68`, SDA 21 / SCL 22 |

GPIO34–36 are input-only and sit on ADC1, which remains usable while Wi-Fi is active.
Each analog divider needs its own external resistor to GND.

> **Hardware status:** the firmware and pin map are provided as a buildable prototype.
> Physical sensor accuracy and long-term stability have **not** been characterised in this
> repository, and no hardware validation results are claimed.

---

## 5. Software Stack

- **Python 3.13** — application and training code.
- **Flask** — local HTTP server, JSON API, and dashboard host.
- **TensorFlow / Keras** — model definition, training, and inference.
- **MobileNetV2** — transfer-learning backbone for spectrogram classification.
- **librosa / NumPy / pandas / scikit-learn / matplotlib / Pillow** — audio loading,
  spectrogram generation, dataset handling, grouped cross-validation, and imaging.
- **Arduino / C++** — ESP32 firmware (`esp32/esp32_sensor/esp32_sensor.ino`).
- **Tailwind + Chart.js** — dashboard styling and live charts (loaded via CDN in
  `templates/index.html`).

---

## 6. Respiratory Sound Classification

Each spectrogram is assigned exactly one of four classes:

| Class | Meaning |
|---|---|
| **Normal** | Clear breath sounds without added adventitious noise. |
| **Crackle** | Discontinuous, popping or bubbling sounds. |
| **Wheeze** | Continuous, musical whistling sounds. |
| **Both** | Crackle and wheeze present in the same window. |

The class order is fixed in `data_pipeline.py` as
`CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]`, matching the sorted class-folder
order used by the training generator.

`Both` is not a recording-level label in the source data: it only ever co-occurs with
another class, which makes it the hardest class and keeps its F1 low. Multi-label audio
forced into a single label per crop imposes an irreducible error floor.

---

## 7. ICBHI 2017 Dataset

The classifier is trained on the **ICBHI 2017 Scientific Challenge** respiratory sound
database (also distributed on Kaggle as the Respiratory Sound Database). It contains
audio from **126 patients** and **256 recordings**, annotated with the four classes above.

Important characteristics that shape this project's evaluation:

- **Patient overlap is real.** 188 of the 256 recording groups contribute cycles to more
  than one class folder, and 28 of 126 patients appear in all four. A naive random split
  therefore leaks near-duplicate breath cycles across the train/test boundary.
- **Splits must be patient-disjoint.** `split_records()` uses `StratifiedGroupKFold` on the
  patient id and raises if any patient appears in two splits: fold 0 is test, fold 1 is
  validation, folds 2–4 are training.
- **Small cohort.** With only 126 patients, a grouped-CV fold trains on roughly 100
  patients, so fold-to-fold variance is high.

The dataset is **not** redistributed here. `process_audio.py` downloads it via `kagglehub`
and requires your own Kaggle credentials.

---

## 8. Repository Structure

```
RASPI/
├── run_server.py                     Flask API + dashboard host
├── data_pipeline.py                  Shared dataset/split/preprocessing (single source of truth)
├── process_audio.py                  Kaggle audio -> spectrogram PNGs
├── generate_vitals.py                Spectrogram labels -> synthetic vitals CSV
├── train_model.py                    MobileNetV2 training + metrics
├── train_multilabel.py               Multi-label training variant
├── tune_thresholds.py                Threshold tuning sweep
├── esp32/
│   ├── esp32_sensor/
│   │   └── esp32_sensor.ino          Device firmware
│   └── config.h                      Wi-Fi, server URL, pin map
├── tools/
│   ├── simulate_esp32.py             Hardware-free ESP32 telemetry simulator
│   ├── verify_pipeline.py            HTTP surface smoke test
│   ├── evaluate_model.py             Held-out metrics + confusion matrix
│   ├── evaluate_sprsound_zero_shot.py Zero-shot evaluation on SPRSound
│   └── audit_dataset.py              Dataset audit: distribution, leakage, image stats
├── templates/
│   └── index.html                    Clinical dashboard (Tailwind + Chart.js)
├── static/images/                    Example spectrograms (normal, crackle, wheeze)
├── recordings/                       Sample WAV captures
├── fold_models/                      Per-fold checkpoints (generated, not committed)
├── respi_sense_model.h5              Trained classifier
├── respi_sense_model_multilabel.h5   Multi-label model
├── patient_vitals_dataset.csv        Synthetic vitals (6,898 rows)
├── threshold_tuning_results.json     Threshold sweep output
├── requirement.txt                   Python dependencies
├── CODEBASE.md                       Detailed architecture and evaluation notes
└── README.md
```

---

## 9. Installation

Requires Python 3.13 and, on Windows, PowerShell.

```powershell
# From the project root
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
.\venv\Scripts\pip.exe install -r requirement.txt
```

`requirement.txt` lists the direct dependencies: `flask`, `tensorflow`, `librosa`,
`kagglehub`, `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `pillow`.

### One-time data and model preparation (optional)

The committed `.h5` models are already trained, so these steps are only needed to rebuild
them from scratch:

```powershell
.\venv\Scripts\python.exe process_audio.py      # requires Kaggle credentials
.\venv\Scripts\python.exe generate_vitals.py
.\venv\Scripts\python.exe train_model.py
```

---

## 10. Running the Flask Dashboard

```powershell
.\venv\Scripts\python.exe run_server.py
```

Then open:

- Dashboard: `http://127.0.0.1:5000`
- On your LAN: `http://<host-ip>:5000`

`FLASK_DEBUG=1` enables the reloader; debug is off by default.

If the dashboard shows a stale build, another process may still hold port 5000:

```powershell
netstat -ano
taskkill /F /PID <pid> /T
```

### Data provenance: simulated vs. measured

The dashboard is designed to be usable with or without hardware:

- **Measured:** values received via `POST /api/telemetry` from a real ESP32, timestamped
  and shown with their `device_id`.
- **Simulated:** when no device has posted within `DEVICE_TIMEOUT` (15 s), the server
  generates a synthetic signal locally. This is a **demo fallback**, not a measurement.

The UI and `/api/status` distinguish the two states; simulated data must never be read as
a physiological reading.

---

## 11. ESP32 Configuration

1. Open `esp32/config.h` and set your network and host address:

   ```cpp
   constexpr char WIFI_SSID[]     = "YOUR_WIFI_SSID";
   constexpr char WIFI_PASSWORD[] = "YOUR_WIFI_PASSWORD";

   // Replace YOUR_PC_LAN_IP with this PC's LAN address (ipconfig -> IPv4 Address).
   constexpr char SERVER_URL[]        = "http://YOUR_PC_LAN_IP:5000/api/telemetry";
   constexpr char SERVER_URL_STATUS[] = "http://YOUR_PC_LAN_IP:5000/api/status";
   ```

   Use the PC's LAN address, **not** `127.0.0.1`, and keep the ESP32 and PC on the same
   subnet.

2. Install the optional sensor libraries via the Arduino Library Manager: `ArduinoJson`
   (**7.x or newer** — the firmware uses `JsonDocument` and `.to<JsonObject>()`),
   `Adafruit MAX30102`, `DHT sensor library`, `Adafruit MPU6050`, `Adafruit BusIO`.
   Missing libraries are detected with `__has_include`, so the sketch can compile with any
   subset of the *optional* sensor libraries installed. This does not guarantee that the
   whole firmware builds: the sketch still requires every constant defined in `config.h`
   (for example `PIN_AIR_QUALITY`), and a missing definition is a compile error regardless
   of which sensor libraries are present.

3. Flash `esp32/esp32_sensor/esp32_sensor.ino`. The device posts every `POST_INTERVAL_MS`
   (1000 ms), matching the dashboard's polling rate.

4. Allow inbound TCP 5000 on the host firewall (run once as administrator):

   ```powershell
   New-NetFirewallRule -DisplayName "Flask5000" -Direction Inbound -LocalPort 5000 -Protocol TCP -Action Allow
   ```

5. Verify without hardware using the simulator:

   ```powershell
   .\venv\Scripts\python.exe tools\simulate_esp32.py
   ```

---

## 12. Model Descriptions

| File | Description |
|---|---|
| `respi_sense_model.h5` | Primary MobileNetV2 classifier. Input is a spectrogram image; output is a single class from `["both", "crackle", "normal", "wheeze"]`. Loaded by `run_server.py` at startup; the server refuses to start if it is missing. |
| `respi_sense_model_multilabel.h5` | Multi-label variant produced by `train_multilabel.py`, allowing more than one sound class per window. |
| `fold_models/fold_1..5.h5` | Per-fold checkpoints from grouped cross-validation (`--save-folds`). Generated artifacts, excluded from the repository. |

Training options of note:

```powershell
.\venv\Scripts\python.exe train_model.py --class-weight-strength 1.0 --fine-tune-layers 30 --dropout 0.3
.\venv\Scripts\python.exe train_model.py --cv-folds 5 --save-folds --cv-only   # grouped CV
.\venv\Scripts\python.exe train_model.py --train-all --cv-epochs 10 --save     # deploy checkpoint
```

**On reported metrics.** The honest estimate is the patient-disjoint grouped-CV mean; a
single split can swing by roughly ten points. `tools\evaluate_model.py` scores whatever
checkpoint is on disk, and a checkpoint built with `--train-all` is scored in-sample and
is therefore optimistic. Consult `CODEBASE.md` for the full methodology and measured
ranges. No claim of clinical accuracy is made or implied.

---

## 13. Screenshots

Example spectrograms used by the classifier (committed under `static/images/`):

![Normal breath spectrogram](static/images/normal_spectrogram.png)

*Normal*

![Crackle spectrogram](static/images/crackle_spectrogram.png)

*Crackle*

![Wheeze spectrogram](static/images/wheeze_spectrogram.png)

*Wheeze*

---

## 14. Limitations

- **Prototype only.** This is an exploratory build, not a product.
- **Not clinically validated.** No clinical trial, regulatory clearance, or formal
  validation has been performed.
- **Not intended for medical diagnosis.** Do not use this system to diagnose, treat, or
  rule out any condition.
- **Simulated data is not a measurement.** The dashboard's fallback signal is synthetic.
- **Small dataset.** 126 patients limits generalisation; performance varies by split.
- **Weak minority classes.** `both` and `wheeze` are difficult and score poorly.
- **Hardware uncharacterised.** Sensor accuracy, drift, and long-term reliability have not
  been established here.
- **Local-only, single-node.** No authentication, encryption, or multi-user support; the
  API is intended for a trusted LAN.

---

## 15. Future Improvements

- Replace the simulated fallback with an explicit "no device" state and data-quality flags.
- Add on-device inference so classification runs on the ESP32 rather than the host.
- Improve minority-class performance with multi-label training and calibrated thresholds.
- Expand the cohort and add external validation on independent sound datasets.
- Add TLS, authentication, and per-device identity for multi-node deployments.
- Characterise sensor accuracy against clinical-grade references.
- Package the dashboard as a container for reproducible deployment.

---

## License

No license has been added yet. Until a license file is present, all rights are reserved by
the author.