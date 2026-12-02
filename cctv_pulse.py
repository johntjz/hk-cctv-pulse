#!/usr/bin/env python3
"""Zero-LLM HK TD CCTV Congestion & Bus-Bunching Sensor (ONNX CPU)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import onnxruntime as ort
import requests

OUT_PATH = Path("cctv_pulse.json")
STATE_PATH = Path(".cache/frame_hashes.json")
ONNX_PATH = Path(".cache/yolo11s.onnx")

CHOKE_CAMERAS = [
    "NL128F",  # North Lantau Hwy near Tung Chung
    "TR101F",  # Tuen Mun Rd - Chai Wan Kok
    "BC101F",  # San Tin Hwy / Fairview
    "K614F",   # Lung Cheung Rd / Chak On
    "K107F",   # Cross-Harbour Tunnel (Kowloon)
    "H207F",   # Cross-Harbour Tunnel (HK)
    "ST109F",  # Lion Rock Tunnel Rd
    "TK105F",  # Tseung Kwan O Tunnel
]

VEHICLE_CLASSES = {2, 3, 5, 7}
BUS_CLASS = 5
CONF_THRES = 0.25
IOU_THRES = 0.45
IMGSZ = 320
BLUR_MIN_VAR = 5.0
TD_HOST = "https://" + "tdcctv" + ".data." + "one.gov.hk"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HKTransitPulse/1.0)"}


def ensure_onnx_model() -> Path:
    if ONNX_PATH.exists():
        return ONNX_PATH
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    model = YOLO("yolo11s.pt")
    exported = Path(model.export(format="onnx", imgsz=IMGSZ, simplify=True))
    exported.replace(ONNX_PATH)
    return ONNX_PATH


def preprocess(bgr: np.ndarray) -> np.ndarray:
    masked = bgr.copy()
    if masked.shape[0] > 210:
        masked[210:, :] = 0

    h, w = masked.shape[:2]
    scale = min(IMGSZ / h, IMGSZ / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(masked, (nw, nh), interpolation=cv2.INTER_LINEAR)

    pad_h, pad_w = (IMGSZ - nh) // 2, (IMGSZ - nw) // 2
    canvas = np.full((IMGSZ, IMGSZ, 3), 114, dtype=np.uint8)
    canvas[pad_h : pad_h + nh, pad_w : pad_w + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(chw)


def infer_vehicles(session: ort.InferenceSession, input_name: str, bgr: np.ndarray) -> tuple[int, int]:
    blob = preprocess(bgr)
    preds = session.run(None, {input_name: blob})[0][0].T

    boxes_xywh = preds[:, :4]
    scores_all = preds[:, 4:]
    cls_ids = np.argmax(scores_all, axis=1)
    confs = scores_all[np.arange(len(cls_ids)), cls_ids]

    keep = (confs >= CONF_THRES) & np.isin(cls_ids, list(VEHICLE_CLASSES))
    if not np.any(keep):
        return 0, 0

    boxes_xywh = boxes_xywh[keep]
    confs = confs[keep]
    cls_ids = cls_ids[keep]

    xywh = boxes_xywh.copy()
    xywh[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
    xywh[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0

    indices = cv2.dnn.NMSBoxes(xywh.tolist(), confs.tolist(), CONF_THRES, IOU_THRES)
    if len(indices) == 0:
        return 0, 0

    idx = np.array(indices).flatten()
    final_cls = cls_ids[idx]
    buses = int(np.sum(final_cls == BUS_CLASS))
    other_vehicles = int(len(final_cls) - buses)
    return other_vehicles, buses


def classify(cars: int, buses: int) -> tuple[str, int]:
    total = cars + buses
    if total >= 13 or buses >= 3:
        return "JAMMED", 6
    if total >= 6 or buses == 2:
        return "BUSY", 2
    return "CLEAR", 0


def fetch_camera(cam_id: str) -> tuple[str, bytes | None, int]:
    try:
        r = requests.get(f"{TD_HOST}/{cam_id}.JPG", headers=HEADERS, allow_redirects=True, timeout=10)
        if r.status_code == 200 and len(r.content) > 1000:
            return cam_id, r.content, r.status_code
        return cam_id, None, r.status_code
    except requests.RequestException as exc:
        print(f"[{cam_id}] fetch error: {exc}")
        return cam_id, None, 0


def main() -> None:
    onnx_file = ensure_onnx_model()
    session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    prev_hashes: dict[str, str] = {}
    if STATE_PATH.exists():
        try:
            prev_hashes = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev_hashes = {}

    new_hashes: dict[str, str] = {}
    cams_out: dict[str, dict[str, int | str]] = {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = {cid: (raw, code) for cid, raw, code in pool.map(fetch_camera, CHOKE_CAMERAS)}

    for cam_id in CHOKE_CAMERAS:
        raw, code = fetched.get(cam_id, (None, 0))
        if not raw:
            print(f"[{cam_id}] OFFLINE (http={code})")
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        sha1 = hashlib.sha1(raw).hexdigest()
        new_hashes[cam_id] = sha1

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[{cam_id}] OFFLINE (decode failed)")
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        roi_gray = cv2.cvtColor(bgr[:210, :], cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())

        if prev_hashes.get(cam_id) == sha1:
            # Keep previous state if TD 2-min snapshot simply hasn't ticked yet on a 5-min boundary
            print(f"[{cam_id}] unchanged sha1, scoring current frame anyway (lap_var={lap_var:.1f})")
        if lap_var < BLUR_MIN_VAR:
            print(f"[{cam_id}] OFFLINE (lap_var={lap_var:.1f})")
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        cars, buses = infer_vehicles(session, input_name, bgr)
        state, delay_min = classify(cars, buses)
        cams_out[cam_id] = {"state": state, "cars": cars, "buses": buses, "delay_min": delay_min}

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(new_hashes, indent=2), encoding="utf-8")

    payload = {"ts": int(time.time()), "cams": cams_out}
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Updated {OUT_PATH} ({OUT_PATH.stat().st_size} bytes): {cams_out}")


if __name__ == "__main__":
    main()
