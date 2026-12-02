import argparse
import json
import random
import time
from urllib.request import Request, urlopen


def build_payload(state):
    state["heart_rate"] = max(50, min(170, state["heart_rate"] + random.randint(-2, 2)))
    state["spo2"] = max(85, min(100, state["spo2"] + random.choice([0, 0, 0, -1, 1])))
    state["chest_expansion"] = max(300, min(650, state["chest_expansion"] + random.randint(-18, 18)))
    state["piezo_vibration"] = max(0, min(120, state["piezo_vibration"] + random.randint(-5, 5)))
    state["air_quality_ppm"] = max(0, min(1000, state["air_quality_ppm"] + random.randint(-6, 6)))

    return {
        "device_id": state["device_id"],
        "vitals": {"heart_rate": state["heart_rate"], "spo2": state["spo2"]},
        "mechanics": {
            "chest_expansion": state["chest_expansion"],
            "piezo_vibration": state["piezo_vibration"],
        },
        "environment": {
            "air_quality_ppm": state["air_quality_ppm"],
            "temperature": round(random.uniform(23.0, 26.5), 1),
            "humidity": round(random.uniform(45.0, 65.0), 1),
        },
        "posture": {"position": state["posture"], "risk": state["posture_risk"]},
    }


def main():
    parser = argparse.ArgumentParser(description="Post synthetic ESP32 telemetry to the Respi-Sense server")
    parser.add_argument("--server", default="http://127.0.0.1:5000", help="Base URL of the running server")
    parser.add_argument("--device-id", default="sim-esp32-01")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between posts")
    parser.add_argument("--count", type=int, default=0, help="Number of posts; 0 runs until interrupted")
    parser.add_argument("--strain", action="store_true", help="Simulate obstructive breathing events")
    args = parser.parse_args()

    state = {
        "device_id": args.device_id,
        "heart_rate": 78,
        "spo2": 97,
        "chest_expansion": 410,
        "piezo_vibration": 15,
        "air_quality_ppm": 45,
        "posture": "Supine (Back)",
        "posture_risk": "Moderate (Sleep Apnea Risk)",
    }

    url = f"{args.server.rstrip('/')}/api/telemetry"
    sent = 0

    print(f"posting to {url} every {args.interval}s (ctrl+c to stop)")
    while args.count == 0 or sent < args.count:
        if args.strain and random.random() < 0.25:
            state["chest_expansion"] = random.randint(520, 650)
            state["spo2"] = random.randint(86, 92)
            state["posture_risk"] = "Elevated - High Effort Breathing"

        payload = build_payload(state)
        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=3) as response:
                body = json.loads(response.read().decode("utf-8"))
                print(f"[{sent + 1:03d}] {response.status} hr={state['heart_rate']} spo2={state['spo2']} "
                      f"chest={state['chest_expansion']} applied={len(body.get('applied', []))}")
        except Exception as exc:
            print(f"[{sent + 1:03d}] error: {exc}")

        sent += 1
        if args.count and sent >= args.count:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")