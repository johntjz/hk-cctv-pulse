#!/usr/bin/env python3
"""Auto-discovers and scores ALL non-AID HK TD CCTV cameras (H*, K*, NL*, etc.)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import onnxruntime as ort
import requests

OUT_PATH = Path("cctv_pulse.json")
STATE_PATH = Path(".cache/frame_hashes.json")
ONNX_PATH = Path(".cache/yolo11s.onnx")

# COCO classes: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = {2, 3, 5, 7}
BUS_CLASS = 5
CONF_THRES = 0.15  # Lowered to 0.15 to catch distant and shaded vehicles in heavy jams
IOU_THRES = 0.55   # Increased to 0.55 so overlapping cars in dense traffic are counted individually
IMGSZ = 320
BLUR_MIN_VAR = 5.0

TD_HOST = "https://" + "tdcctv" + ".data." + "one.gov.hk"
CAM_XML_URL = (
    "https://" + "static.data.gov.hk" + "/td/traffic-snapshot-images/code/Traffic_Camera_Locations_En.xml"
)
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; HKTransitPulse/1.0)"}

FALLBACK_CAMERAS = [
    "NL128F", "NL022F", "NL206F", "H207F", "H305F", "H803F",
    "TR101F", "BC101F", "K614F", "K107F", "ST109F", "TK101F",
]


def discover_non_aid_cameras() -> list[str]:
    """Pull official TD XML and return all non-AID legacy cameras (H*, K*, NL*, etc.)."""
    try:
        r = requests.get(CAM_XML_URL, headers=HEADERS, timeout=12)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        keys = []
        for elem in root.iter():
            if elem.tag.endswith("key") and elem.text:
                cid = elem.text.strip().upper()
                if not cid.startswith("AID"):
                    keys.append(cid)
        unique_keys = sorted(set(keys))
        if unique_keys:
            print(f"Discovered {len(unique_keys)} non-AID cameras from TD XML.")
            return unique_keys
    except Exception as exc:
        print(f"XML discovery fallback ({exc})")
    return FALLBACK_CAMERAS


def ensure_onnx_model() -> Path:
    if ONNX_PATH.exists():
        return ONNX_PATH
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO

    model = YOLO("yolo11s.pt")
    exported = Path(model.export(format="onnx", imgsz=IMGSZ, simplify=True))
    exported.replace(ONNX_PATH)
    return ONNX_PATH


def is_yellow_no_service(bgr: np.ndarray) -> bool:
    """Detect HK TD yellow 'No Service' maintenance card."""
    crop = bgr[:210, :]
    b, g, r = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    yellow_mask = (r > 190) & (g > 150) & (b < 70)
    return float(np.mean(yellow_mask)) > 0.35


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
    """Require total >= 8 alongside buses >= 4 so 2 HK trams on empty tracks don't trigger JAMMED."""
    total = cars + buses
    if total >= 13 or (buses >= 4 and total >= 8):
        return "JAMMED", 6
    if total >= 6 or buses >= 2:
        return "BUSY", 2
    return "CLEAR", 0


def fetch_camera(cam_id: str) -> tuple[str, bytes | None]:
    try:
        r = requests.get(f"{TD_HOST}/{cam_id}.JPG", headers=HEADERS, allow_redirects=True, timeout=8)
        if r.status_code == 200 and len(r.content) > 1000:
            return cam_id, r.content
    except requests.RequestException:
        pass
    return cam_id, None


def main() -> None:
    t_start = time.perf_counter()
    cameras = discover_non_aid_cameras()
    onnx_file = ensure_onnx_model()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(onnx_file), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    new_hashes: dict[str, str] = {}
    cams_out: dict[str, dict[str, int | str]] = {}

    with ThreadPoolExecutor(max_workers=24) as pool:
        fetched = dict(pool.map(fetch_camera, cameras))

    online_count = 0
    for cam_id in cameras:
        raw = fetched.get(cam_id)
        if not raw:
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        new_hashes[cam_id] = hashlib.sha1(raw).hexdigest()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or is_yellow_no_service(bgr):
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        roi_gray = cv2.cvtColor(bgr[:210, :], cv2.COLOR_BGR2GRAY)
        if float(cv2.Laplacian(roi_gray, cv2.CV_64F).var()) < BLUR_MIN_VAR:
            cams_out[cam_id] = {"state": "OFFLINE", "cars": 0, "buses": 0, "delay_min": 0}
            continue

        cars, buses = infer_vehicles(session, input_name, bgr)
        state, delay_min = classify(cars, buses)
        cams_out[cam_id] = {"state": state, "cars": cars, "buses": buses, "delay_min": delay_min}
        online_count += 1

    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(new_hashes), encoding="utf-8")

    payload = {"ts": int(time.time()), "cams": cams_out}
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    elapsed = time.perf_counter() - t_start
    print(f"Scored {len(cameras)} non-AID cams ({online_count} live) in {elapsed:.1f}s -> {OUT_PATH.stat().st_size} bytes")


if __name__ == "__main__":
    main()
