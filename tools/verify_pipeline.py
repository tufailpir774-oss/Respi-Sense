import argparse
import json
import random
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "datasets"
CLASS_NAMES = ["both", "crackle", "normal", "wheeze"]
BOUNDARY = 1024


def multipart_body(field_name, file_path):
    boundary = f"----RespiSense{BOUNDARY}"
    image_bytes = file_path.read_bytes()

    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{file_path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8")

    return b"".join([header, image_bytes, f"\r\n--{boundary}--\r\n".encode("utf-8")]), boundary


def request_json(url, method="GET", body=None, content_type="application/json"):
    request = Request(url, data=body, method=method)
    if body is not None:
        request.add_header("Content-Type", content_type)

    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raw = error.read().decode("utf-8")
        try:
            return error.code, json.loads(raw)
        except json.JSONDecodeError:
            return error.code, {"raw": raw}


def check(label, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}{f' -- {detail}' if detail else ''}")
    return condition


def classify(base, sample):
    body, boundary = multipart_body("image", sample)
    status, prediction = request_json(
        f"{base}/api/predict",
        method="POST",
        body=body,
        content_type=f"multipart/form-data; boundary={boundary}",
    )
    return status, prediction


def main():
    parser = argparse.ArgumentParser(description="Smoke test the Respi-Sense HTTP surface")
    parser.add_argument("--server", default="http://127.0.0.1:5000")
    args = parser.parse_args()

    base = args.server.rstrip("/")
    results = []

    with urlopen(f"{base}/", timeout=15) as response:
        html = response.read().decode("utf-8")
    results.append(
        check(
            "GET / serves dashboard",
            response.status == 200 and "RESPI-SENSE" in html and "/api/stream" in html,
            f"{len(html)} bytes",
        )
    )

    status, before = request_json(f"{base}/api/status")
    results.append(
        check(
            "GET /api/status",
            status == 200,
            f"api_version={before.get('api_version')} device_connected={before['device_connected']}",
        )
    )
    results.append(check("model present", before["model_present"]))

    heart_rate = random.randint(60, 110)
    payload = {
        "device_id": "smoke-test",
        "vitals": {"heart_rate": heart_rate, "spo2": 94},
        "mechanics": {"chest_expansion": 530, "piezo_vibration": 42},
        "environment": {"air_quality_ppm": 120, "temperature": 25.3, "humidity": 51.0},
        "posture": {"position": "Upright (Sitting)", "risk": "Low"},
        "diagnostics": {"cough_profile": "Wet/Productive", "obstruction_index": 0.55, "trigger_warning": "test"},
    }
    status, applied = request_json(
        f"{base}/api/telemetry",
        method="POST",
        body=json.dumps(payload).encode("utf-8"),
    )
    results.append(check("POST /api/telemetry", status == 200, f"applied={len(applied.get('applied', []))} fields"))

    status, after = request_json(f"{base}/api/status")
    results.append(check("device marked connected", after["device_connected"], f"id={after['device_id']}"))

    status, stream = request_json(f"{base}/api/stream")
    current = stream["current"]
    results.append(
        check(
            "GET /api/stream reflects posted telemetry",
            current["vitals"]["heart_rate"] == heart_rate and current["mechanics"]["chest_expansion"] == 530,
            f"hr={current['vitals']['heart_rate']} chest={current['mechanics']['chest_expansion']}",
        )
    )
    results.append(check("history entries present", len(stream["history"]) > 0, f"{len(stream['history'])} rows"))

    status, rejected = request_json(
        f"{base}/api/telemetry",
        method="POST",
        body=json.dumps({"nonsense": True}).encode("utf-8"),
    )
    results.append(
        check(
            "rejects unknown payload",
            status == 400,
            f"status={status} body={json.dumps(rejected)[:200]}",
        )
    )

    sample = next(iter((DATASET_DIR / "normal").glob("*.png")), None)
    if sample is None:
        results.append(check("POST /api/predict", False, "no sample spectrogram found"))
    else:
        body, boundary = multipart_body("image", sample)
        status, prediction = request_json(
            f"{base}/api/predict",
            method="POST",
            body=body,
            content_type=f"multipart/form-data; boundary={boundary}",
        )
        results.append(
            check(
                "POST /api/predict",
                status == 200 and 0.0 <= prediction["confidence"] <= 1.0,
                f"{sample.name} -> {prediction['label']} @ {prediction['confidence']}",
            )
        )
        results.append(
            check(
                "diagnostics updated by prediction",
                prediction["diagnostics"]["trigger_warning"] != "test",
                prediction["diagnostics"]["trigger_warning"],
            )
        )

    status, served = request_json(f"{base}/api/telemetry", method="POST", body=json.dumps(payload).encode("utf-8"))
    results.append(check("telemetry still accepted after predict", status == 200, f"status={status}"))

    for class_name in CLASS_NAMES:
        sample = next(iter((DATASET_DIR / class_name).glob("*.png")), None)
        if sample is None:
            results.append(check(f"classify {class_name}", False, "no sample found"))
            continue
        status, prediction = classify(base, sample)
        results.append(
            check(
                f"classify {class_name}",
                status == 200 and prediction["label"] in CLASS_NAMES,
                f"{sample.name} -> {prediction['label']} @ {prediction['confidence']}",
            )
        )

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()