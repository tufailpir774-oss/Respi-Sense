import os
import random
import time
import traceback
from pathlib import Path
from flask import Flask, jsonify, make_response, render_template, request

import threading
import hashlib
import json as _json

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

SPR_DATASET_DIR = Path(r"D:\RespiSense_Data\SPRSound-main\SPRSound-main\BioCAS2022\train2022_wav")
BATCH_CACHE_PATH = BASE_DIR / "batch_results_cache.json"

batch_state = {
    "status": "idle",  # idle, scanning, processing, complete, error
    "total": 0,
    "completed": 0,
    "failed": 0,
    "current_file": "",
    "results": [],
    "error": None,
    "started_at": None,
    "cache_hash": None,
}
batch_lock = threading.Lock()
batch_thread = None


def _compute_cache_hash(wav_files):
    """Compute a hash of file paths and modification times for cache invalidation."""
    h = hashlib.md5()
    for f in sorted(wav_files):
        try:
            stat = f.stat()
            h.update(f"{f}:{stat.st_size}:{stat.st_mtime}".encode())
        except Exception:
            pass
    try:
        h.update(str(MODEL_PATH.stat().st_mtime).encode() if MODEL_PATH.exists() else b"")
    except Exception:
        pass
    return h.hexdigest()


def _scan_wav_files():
    """Recursively scan for WAV files."""
    if not SPR_DATASET_DIR.exists():
        return []
    return sorted(SPR_DATASET_DIR.rglob("*.wav"))


def _process_single_audio(wav_path):
    """Process a single audio file and return result dict."""
    try:
        audio_bytes = wav_path.read_bytes()
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050)

        if len(y) == 0:
            return {"file": wav_path.name, "status": "error", "error": "empty audio"}

        duration = len(y) / sr
        if duration < 0.5:
            return {"file": wav_path.name, "status": "error", "error": f"too short ({duration:.1f}s)"}
        if duration > 30:
            return {"file": wav_path.name, "status": "error", "error": f"too long ({duration:.1f}s)"}

        # Generate spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        figure = plt.figure(figsize=(2, 2))
        librosa.display.specshow(mel_db, sr=sr)
        plt.axis("off")

        buf = io.BytesIO()
        figure.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(figure)
        buf.seek(0)

        with Image.open(buf) as handle:
            img = handle.convert("RGB").resize((224, 224), Image.BILINEAR)
            array = np.asarray(img, dtype="float32") / 255.0

        # Predict
        probabilities = load_model().predict(np.expand_dims(array, axis=0), verbose=0)[0]
        index = int(probabilities.argmax())
        label = CLASS_NAMES[index]
        confidence = float(probabilities[index])

        # Waveform (downsampled)
        step = max(1, len(y) // 500)
        waveform = y[::step][:500].tolist()

        # Spectrogram base64
        buf.seek(0)
        spec_b64 = base64.b64encode(buf.read()).decode("utf-8")

        return {
            "file": wav_path.name,
            "path": str(wav_path),
            "status": "ok",
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probabilities)},
            "duration_s": round(duration, 2),
            "waveform": waveform,
            "spectrogram_b64": spec_b64,
        }
    except Exception as exc:
        return {"file": wav_path.name, "status": "error", "error": str(exc)}


def _batch_worker():
    """Background worker for batch processing."""
    global batch_thread
    try:
        with batch_lock:
            batch_state["status"] = "scanning"
            batch_state["started_at"] = time.time()

        wav_files = _scan_wav_files()

        with batch_lock:
            batch_state["total"] = len(wav_files)
            batch_state["completed"] = 0
            batch_state["failed"] = 0
            batch_state["results"] = []

        cache_hash = _compute_cache_hash(wav_files)

        # Check cache
        if BATCH_CACHE_PATH.exists():
            try:
                with open(BATCH_CACHE_PATH) as f:
                    cached = _json.load(f)
                if cached.get("cache_hash") == cache_hash:
                    with batch_lock:
                        batch_state["results"] = cached["results"]
                        batch_state["completed"] = len([r for r in cached["results"] if r["status"] == "ok"])
                        batch_state["failed"] = len([r for r in cached["results"] if r["status"] == "error"])
                        batch_state["status"] = "complete"
                        batch_state["cache_hash"] = cache_hash
                    return
            except Exception:
                pass

        with batch_lock:
            batch_state["status"] = "processing"

        results = []
        for i, wav_path in enumerate(wav_files):
            with batch_lock:
                batch_state["current_file"] = wav_path.name
                batch_state["completed"] = i

            result = _process_single_audio(wav_path)
            results.append(result)

            with batch_lock:
                batch_state["results"] = results
                if result["status"] == "ok":
                    batch_state["completed"] = i + 1
                else:
                    batch_state["failed"] += 1

        # Save cache
        try:
            with open(BATCH_CACHE_PATH, "w") as f:
                _json.dump({"cache_hash": cache_hash, "results": results}, f)
        except Exception:
            pass

        with batch_lock:
            batch_state["status"] = "complete"
            batch_state["current_file"] = ""
            batch_state["cache_hash"] = cache_hash

    except Exception as exc:
        with batch_lock:
            batch_state["status"] = "error"
            batch_state["error"] = str(exc)


def start_batch_processing():
    """Start batch processing in background thread."""
    global batch_thread
    if batch_thread is not None and batch_thread.is_alive():
        return
    batch_thread = threading.Thread(target=_batch_worker, daemon=True)
    batch_thread.start()


@app.route("/api/batch/status")
def batch_status():
    try:
        with batch_lock:
            result = {
                "status": batch_state["status"],
                "total": batch_state["total"],
                "completed": batch_state["completed"],
                "failed": batch_state["failed"],
                "current_file": batch_state["current_file"],
                "started_at": batch_state["started_at"],
                "error": batch_state["error"],
            }
        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/batch/results")
def batch_results():
    with batch_lock:
        # Return summary without waveform/spectrogram (too large)
        summary = []
        for r in batch_state["results"]:
            entry = {
                "file": r["file"],
                "status": r["status"],
            }
            if r["status"] == "ok":
                entry["label"] = r["label"]
                entry["confidence"] = r["confidence"]
                entry["duration_s"] = r["duration_s"]
                entry["probabilities"] = r["probabilities"]
            else:
                entry["error"] = r.get("error", "unknown")
            summary.append(entry)
        return jsonify({
            "status": batch_state["status"],
            "total": batch_state["total"],
            "completed": batch_state["completed"],
            "failed": batch_state["failed"],
            "results": summary,
        })


@app.route("/api/batch/result/<path:filename>")
def batch_result_detail(filename):
    with batch_lock:
        for r in batch_state["results"]:
            if r["file"] == filename and r["status"] == "ok":
                return jsonify(r)
    return jsonify({"error": "not found"}), 404


from data_pipeline import CLASS_NAMES, MODEL_PATH, spectrogram_array
import tensorflow as tf


DEVICE_TIMEOUT = 15
SIMULATION_PERIOD = 2
API_VERSION = "2026.10.03-model-v2"

OBSTRUCTION_BY_CLASS = {
    "normal": 0.1,
    "crackle": 0.3,
    "wheeze": 0.6,
    "both": 0.85,
}
COUGH_BY_CLASS = {
    "normal": "Dry/Clear",
    "crackle": "Wet/Productive",
    "wheeze": "Dry/None",
    "both": "Wet/Productive",
}
WARNING_BY_CLASS = {
    "normal": "Airway Clear",
    "crackle": "Crackle Detected - Suspected Fluid",
    "wheeze": "Wheeze Detected - Narrowed Airway",
    "both": "Severe Distress - Combined Obstruction",
}

TELEMETRY_SCHEMA = {
    "vitals": {"heart_rate": int, "spo2": int, "ecg": object},
    "mechanics": {"chest_expansion": int, "piezo_vibration": int},
    "environment": {"air_quality_ppm": int, "temperature": float, "humidity": float},
    "posture": {"position": str, "risk": str},
    "diagnostics": {
        "cough_profile": str,
        "obstruction_index": float,
        "trigger_warning": str,
    },
}

telemetry_data = {
    "vitals": {"heart_rate": 78, "spo2": 97, "ecg": 0},
    "mechanics": {"chest_expansion": 410, "piezo_vibration": 15},
    "environment": {"air_quality_ppm": 45, "temperature": 24.5, "humidity": 55.0},
    "posture": {"position": "Supine (Back)", "risk": "Moderate (Sleep Apnea Risk)"},
    "diagnostics": {
        "cough_profile": "Wet/Productive",
        "obstruction_index": 0.2,
        "trigger_warning": "None",
    },
}

history_logs = [
    {"time": "10:14 AM", "event": "Wheeze Detected", "duration": "45 sec", "trigger": "High Humidity"},
    {"time": "02:30 AM", "event": "SpO2 Drop (92%)", "duration": "3 min", "trigger": "Supine Posture"},
    {"time": "Yesterday", "event": "Wet Cough Cluster", "duration": "10 min", "trigger": "Unknown"},
]

_model = None
device_last_seen = None
device_id = None
simulation_last_run = 0.0
obstruction_alerted = False


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"{MODEL_PATH.name} is missing; run train_model.py first")
        _model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"Loaded {MODEL_PATH.name}: classes={CLASS_NAMES}")
    return _model


def device_is_connected():
    return device_last_seen is not None and (time.time() - device_last_seen) <= DEVICE_TIMEOUT


def coerce(value, target_type):
    if target_type is object:
        if isinstance(value, list):
            return [int(v) for v in value if isinstance(v, (int, float))]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
        return None
    if target_type is str:
        return value.strip() if isinstance(value, str) and value.strip() else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return target_type(value)


def schema_summary():
    return {section: sorted(fields) for section, fields in TELEMETRY_SCHEMA.items()}


def merge_telemetry(payload):
    applied = []
    for section, fields in TELEMETRY_SCHEMA.items():
        block = payload.get(section)
        if not isinstance(block, dict):
            continue
        for field, expected_type in fields.items():
            if field not in block:
                continue
            value = coerce(block[field], expected_type)
            if value is None:
                continue
            telemetry_data[section][field] = value
            applied.append(f"{section}.{field}")
    return applied


def log_obstruction_event():
    global obstruction_alerted

    index = telemetry_data["diagnostics"]["obstruction_index"]
    if index >= 0.6 and not obstruction_alerted:
        obstruction_alerted = True
        history_logs.insert(
            0,
            {
                "time": time.strftime("%I:%M %p"),
                "event": "Airway Obstruction Event",
                "duration": "live",
                "trigger": telemetry_data["diagnostics"]["trigger_warning"],
            },
        )
        del history_logs[10:]
    elif index < 0.4:
        obstruction_alerted = False


def advance_simulation():
    global simulation_last_run

    now = time.time()
    if now - simulation_last_run < SIMULATION_PERIOD:
        return
    simulation_last_run = now

    vitals = telemetry_data["vitals"]
    mechanics = telemetry_data["mechanics"]
    vitals["heart_rate"] = max(45, min(180, vitals["heart_rate"] + random.randint(-2, 2)))
    vitals["spo2"] = max(85, min(100, vitals["spo2"] + random.choice([0, 0, 0, -1, 1])))
    mechanics["chest_expansion"] = max(300, min(650, mechanics["chest_expansion"] + random.randint(-15, 15)))
    mechanics["piezo_vibration"] = max(0, min(120, mechanics["piezo_vibration"] + random.randint(-4, 4)))

    if mechanics["chest_expansion"] > 450:
        telemetry_data["diagnostics"]["obstruction_index"] = 0.7
        telemetry_data["diagnostics"]["trigger_warning"] = "High Chest Effort + Low Airflow"
    else:
        telemetry_data["diagnostics"]["obstruction_index"] = 0.2
        telemetry_data["diagnostics"]["trigger_warning"] = "Airway Clear"
    log_obstruction_event()


from werkzeug.exceptions import HTTPException

@app.errorhandler(Exception)
def handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return jsonify({"error": error.name, "detail": error.description}), error.code
    traceback.print_exc()
    return jsonify({"error": "internal server error", "detail": f"{type(error).__name__}: {error}"}), 500


@app.route("/")
def index():
    response = make_response(render_template("index.html"))
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


@app.route("/api/stream")
def stream_data():
    if not device_is_connected():
        # No device connected: return unavailable sensor status
        unavailable_data = {
            "vitals": {"heart_rate": None, "spo2": None, "ecg": None},
            "mechanics": {"chest_expansion": None, "piezo_vibration": None},
            "environment": {"air_quality_ppm": None, "temperature": None, "humidity": None},
            "posture": {"position": "Sensor unavailable", "risk": "No ESP32 connected"},
            "diagnostics": telemetry_data["diagnostics"],
        }
        return jsonify({"current": unavailable_data, "history": history_logs, "device_connected": False})
    return jsonify({"current": telemetry_data, "history": history_logs, "device_connected": True})


@app.route("/api/telemetry", methods=["POST"])
def ingest_telemetry():
    global device_last_seen, device_id

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "expected a JSON object body"}), 400

    applied = merge_telemetry(payload)
    if not applied:
        return jsonify({"error": "no recognised telemetry fields", "expected": schema_summary()}), 400

    device_last_seen = time.time()
    if isinstance(payload.get("device_id"), str):
        device_id = payload["device_id"]

    log_obstruction_event()
    return jsonify({"status": "ok", "applied": applied})


@app.route("/api/status")
def status():
    return jsonify(
        {
            "api_version": API_VERSION,
            "device_connected": device_is_connected(),
            "device_id": device_id,
            "seconds_since_last_post": None if device_last_seen is None else round(time.time() - device_last_seen, 1),
            "model_loaded": _model is not None,
            "model_present": MODEL_PATH.exists(),
        }
    )


@app.route("/api/simulate")
def simulate():
    """Return simulated HR and SpO2 for college demo (clearly marked as DEMO DATA)."""
    import random
    return jsonify({
        "demo": True,
        "source": "simulation",
        "timestamp": time.time(),
        "heart_rate": random.randint(68, 82),
        "spo2": random.randint(95, 99),
    })


import base64
import io
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa.display
from PIL import Image

# ... existing code ...

@app.route("/api/predict-audio", methods=["POST"])
def predict_audio():
    if "audio" not in request.files:
        return jsonify({"error": "multipart field 'audio' is required (WAV format)"}), 400

    upload = request.files["audio"]
    if not upload.filename:
        return jsonify({"error": "empty upload"}), 400

    if not upload.filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
        return jsonify({"error": "unsupported format; use WAV, MP3, FLAC, or OGG"}), 400

    try:
        import numpy as np
        import io
        import base64
        import librosa
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import librosa.display
        from PIL import Image
        audio_bytes = upload.read()
        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=22050)

        if len(y) == 0:
            return jsonify({"error": "audio file is empty or unreadable"}), 400

        duration = len(y) / sr
        if duration < 0.5:
            return jsonify({"error": f"audio too short ({duration:.1f}s); minimum 0.5s"}), 400
        if duration > 30:
            return jsonify({"error": f"audio too long ({duration:.1f}s); maximum 30s"}), 400

        # Generate waveform (downsampled to ~500 points for display)
        waveform_points = 500
        step = max(1, len(y) // waveform_points)
        waveform = y[::step][:waveform_points].tolist()

        # Generate mel spectrogram (matching process_audio.py exactly)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)

        figure = plt.figure(figsize=(2, 2))
        librosa.display.specshow(mel_db, sr=sr)
        plt.axis("off")

        buf = io.BytesIO()
        figure.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(figure)
        buf.seek(0)

        with Image.open(buf) as handle:
            img = handle.convert("RGB").resize((224, 224), Image.BILINEAR)
            array = np.asarray(img, dtype="float32") / 255.0

        # Run prediction
        probabilities = load_model().predict(np.expand_dims(array, axis=0), verbose=0)[0]
        index = int(probabilities.argmax())
        label = CLASS_NAMES[index]
        confidence = float(probabilities[index])

        # Encode spectrogram as base64
        buf.seek(0)
        spec_b64 = base64.b64encode(buf.read()).decode("utf-8")

        diagnostics = telemetry_data["diagnostics"]
        diagnostics["obstruction_index"] = OBSTRUCTION_BY_CLASS[label]
        diagnostics["cough_profile"] = COUGH_BY_CLASS[label]
        diagnostics["trigger_warning"] = WARNING_BY_CLASS[label]

        return jsonify({
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probabilities)},
            "diagnostics": diagnostics,
            "waveform": waveform,
            "spectrogram_b64": spec_b64,
            "duration_s": round(duration, 2),
            "sample_rate": sr,
            "source": "uploaded_audio",
        })

    except Exception as exc:
        return jsonify({"error": f"audio processing failed: {exc}"}), 400

    upload = request.files["image"]
    if not upload.filename:
        return jsonify({"error": "empty upload"}), 400

    try:
        import numpy as np

        batch = np.expand_dims(spectrogram_array(upload.stream), axis=0)
        probabilities = load_model().predict(batch, verbose=0)[0]
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"error": f"prediction failed: {exc}"}), 400

    index = int(probabilities.argmax())
    label = CLASS_NAMES[index]
    confidence = float(probabilities[index])

    diagnostics = telemetry_data["diagnostics"]
    diagnostics["obstruction_index"] = OBSTRUCTION_BY_CLASS[label]
    diagnostics["cough_profile"] = COUGH_BY_CLASS[label]
    diagnostics["trigger_warning"] = WARNING_BY_CLASS[label]
    log_obstruction_event()

    return jsonify(
        {
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probabilities)},
            "diagnostics": diagnostics,
        }
    )


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "multipart field 'image' is required"}), 400

    upload = request.files["image"]
    if not upload.filename:
        return jsonify({"error": "empty upload"}), 400

    try:
        import numpy as np

        batch = np.expand_dims(spectrogram_array(upload.stream), axis=0)
        probabilities = load_model().predict(batch, verbose=0)[0]
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        return jsonify({"error": f"prediction failed: {exc}"}), 400

    index = int(probabilities.argmax())
    label = CLASS_NAMES[index]
    confidence = float(probabilities[index])

    diagnostics = telemetry_data["diagnostics"]
    diagnostics["obstruction_index"] = OBSTRUCTION_BY_CLASS[label]
    diagnostics["cough_profile"] = COUGH_BY_CLASS[label]
    diagnostics["trigger_warning"] = WARNING_BY_CLASS[label]
    log_obstruction_event()

    return jsonify(
        {
            "label": label,
            "confidence": round(confidence, 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probabilities)},
            "diagnostics": diagnostics,
        }
    )


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG") == "1"
    print(f"Respi-Sense server on port 5000 (debug={debug}, model={MODEL_PATH.name if MODEL_PATH.exists() else 'absent'})")
    # Start batch processing of SPRSound dataset in background
    print(f"Starting batch processing of SPRSound dataset: {SPR_DATASET_DIR}")
    start_batch_processing()
    app.run(host="0.0.0.0", port=5000, debug=debug)