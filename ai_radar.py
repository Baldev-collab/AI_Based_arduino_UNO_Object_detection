
"""
AI RADAR DETECTION SYSTEM
Known and Unknown Object Recognition
Camera and Radar Proximity Detection

Precision profile:
    Higher confidence cutoffs and two-frame confirmation reduce false positives.
    UNKNOWN labels are limited to categories learned by the general YOLO model;
    this is not unrestricted recognition of every possible object.

Models:
    YOLO-World: Target object recognition
    YOLO26n: General object detection and UNKNOWN classification

Target classes:
    Book, Mobile Phone, Water Bottle, Watch, Laptop,
    Backpack, Spectacles, Person, Chair, Bench,
    Monitor, Pen, Bed, Gym Shaker, Box

Additional:
    UNKNOWN: Recognized general-model categories outside
             the project's target classes.

Hardware:
    Laptop webcam: index 0
    Arduino: COM7, 9600 baud
    HC-SR04: Distance measurement

Processing:
    127.0.0.1:5005

Install:
    python -m pip install --upgrade ultralytics opencv-python pyserial

Run:
    python -u ai_radar.py
"""

import csv
from concurrent.futures import ThreadPoolExecutor
import os
import queue
import socket
import threading
import time
import tkinter as tk

from datetime import datetime
from pathlib import Path
from tkinter import ttk, messagebox, filedialog

import cv2

from ultralytics import YOLO, YOLOWorld


# ============================================================
# 1. OPTIONAL SERIAL SUPPORT
# ============================================================

try:
    import serial
    SERIAL_AVAILABLE = True

except ImportError:
    serial = None
    SERIAL_AVAILABLE = False


# ============================================================
# 2. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Arduino
ARDUINO_ENABLED = True
ARDUINO_PORT = "COM7"
ARDUINO_BAUD = 9600
ARDUINO_TIMEOUT = 0.20

# Processing
PROCESSING_ENABLED = True
PROCESSING_HOST = "127.0.0.1"
PROCESSING_PORT = 5005

# Laptop webcam
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Model paths
WORLD_MODEL_PATH = BASE_DIR / "yolov8s-worldv2.pt"
COCO_MODEL_PATH = BASE_DIR / "yolo26n.pt"

ENABLE_COCO_FALLBACK = True

# Hardware performance
DEVICE_SETTING = "auto"  # Select CUDA GPU 0 when available; otherwise CPU.
USE_HALF_PRECISION = True  # FP16 reduces VRAM use and can improve RTX 3050 throughput.
GPU_WARMUP = True

WORLD_IMAGE_SIZE = 640
COCO_IMAGE_SIZE = 512

# Precision-first thresholds. Raising these values reduces false positives.
WORLD_MIN_CONFIDENCE = 0.30
COCO_CONFIDENCE = 0.45
UNKNOWN_CONFIDENCE = 0.58

WORLD_INFERENCE_INTERVAL = 6
COCO_INFERENCE_INTERVAL = 15

MAX_DETECTIONS = 20

# Maximum objects displayed simultaneously (known targets have priority).
MAX_OBJECTS_PER_FRAME = 4

# IoU settings
NMS_IOU = 0.45
DUPLICATE_IOU = 0.50

# World-model confidence thresholds
CLASS_CONFIDENCE = {
    "Book": 0.43,
    "Mobile Phone": 0.45,
    "Water Bottle": 0.47,
    "Watch": 0.50,
    "Laptop": 0.43,
    "Backpack": 0.45,
    "Spectacles": 0.50,
    "Person": 0.50,
    "Chair": 0.45,
    "Bench": 0.48,
    "Monitor": 0.47,
    "Pen": 0.55,
    "Bed": 0.48,
    "Gym Shaker": 0.52,
    "Box": 0.48
}

# UNKNOWN classification
UNKNOWN_THRESHOLD = UNKNOWN_CONFIDENCE

# Radar proximity threshold.
NEAR_RADAR_CM = 100.0

# Camera proximity is estimated from the bounding-box area.
# This is NOT a metric distance measurement.
NEAR_CAMERA_AREA_RATIO = 0.08

# Temporal confirmation
TRACK_IOU_THRESHOLD = 0.25
TRACK_CONFIRM_HITS = 2
TRACK_MAX_AGE_SECONDS = 3.0
TRACK_DISPLAY_HOLD_SECONDS = 1.0

# HC-SR04 threat levels
HIGH_DISTANCE_CM = 20.0
MEDIUM_DISTANCE_CM = 40.0
SENSOR_STALE_SECONDS = 2.5

# Logging
LOG_INTERVAL_SECONDS = 3.0

LOG_FILE = BASE_DIR / "detection_logs.csv"

CSV_HEADERS = [
    "Timestamp",
    "Object",
    "Confidence",
    "HC-SR04 Distance (cm)",
    "Servo Angle (degrees)",
    "Threat Level",
    "Camera Proximity",
    "Radar Proximity"
]


# ============================================================
# 3. TARGET OBJECT PROMPTS
# ============================================================

TARGET_PROMPT_GROUPS = {
    "Book": ["book"],
    "Mobile Phone": ["smartphone"],
    "Water Bottle": ["water bottle"],
    "Watch": ["wristwatch"],
    "Laptop": ["laptop computer"],
    "Backpack": ["backpack"],
    "Spectacles": ["eyeglasses"],
    "Person": ["person"],
    "Chair": ["chair"],
    "Bench": ["bench"],
    "Monitor": ["computer monitor"],
    "Pen": ["ballpoint pen"],
    "Bed": ["bed"],
    "Gym Shaker": ["protein shaker bottle"],
    "Box": ["cardboard box"]
}


# Generate World prompt mapping.

WORLD_PROMPTS = []

PROMPT_TO_PROJECT_LABEL = {}

for project_label, phrases in TARGET_PROMPT_GROUPS.items():

    for phrase in phrases:

        prompt_id = len(WORLD_PROMPTS)

        WORLD_PROMPTS.append(phrase)

        PROMPT_TO_PROJECT_LABEL[prompt_id] = project_label


TARGET_LABELS = list(TARGET_PROMPT_GROUPS.keys())


# ============================================================
# 4. YOLO26 GENERAL CLASS MAPPING
# ============================================================

# Known general-model classes are mapped to project labels.
# Other recognized classes become UNKNOWN.

COCO_TARGET_MAP = {

    "person": "Person",

    "book": "Book",

    "cell phone": "Mobile Phone",

    "laptop": "Laptop",

    "backpack": "Backpack",

    "chair": "Chair",

    "bench": "Bench",

    "bed": "Bed"
}

# Generic bottle is deliberately not classified as Water Bottle.
# Generic TV is not automatically classified as Monitor.


# ============================================================
# 5. SHARED STATE
# ============================================================

stop_event = threading.Event()

sensor_lock = threading.Lock()

processing_lock = threading.Lock()

sensor_angle = 90
sensor_distance = -1.0
sensor_last_update = 0.0

processing_socket = None
last_processing_attempt = 0.0

log_queue = queue.Queue()
ui_queue = queue.Queue()

last_logged_at = {}

ACTIVE_DEVICE = "cpu"

# Camera capture runs independently so slow AI inference does not leave
# old frames queued in the webcam driver.
camera_frame_lock = threading.Lock()
latest_camera_frame = None


def camera_capture_worker(camera):
    global latest_camera_frame

    while not stop_event.is_set():
        success, frame = camera.read()

        if not success or frame is None:
            time.sleep(0.005)
            continue

        with camera_frame_lock:
            latest_camera_frame = frame


def get_latest_camera_frame():
    with camera_frame_lock:
        if latest_camera_frame is None:
            return None
        return latest_camera_frame.copy()



# ============================================================
# 6. DEVICE SELECTION
# ============================================================

def select_device():

    if DEVICE_SETTING != "auto":
        return DEVICE_SETTING

    try:

        import torch

        if torch.cuda.is_available():

            torch.backends.cudnn.benchmark = True
            try:
                torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
            except Exception:
                pass
            try:
                torch.set_num_interop_threads(1)
            except Exception:
                pass

            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"[AI] CUDA GPU detected: {gpu_name} ({gpu_memory_gb:.1f} GB)")
            print("[AI] FP16 inference:", USE_HALF_PRECISION)
            return "0"

        try:
            torch.set_num_threads(
                max(1, min(6, os.cpu_count() or 4))
            )

        except Exception:
            pass

        try:
            torch.set_num_interop_threads(2)

        except Exception:
            pass

    except Exception:
        pass

    print("[AI] Using CPU.")

    return "cpu"


# ============================================================
# 7. MODEL LOADING
# ============================================================

def load_models():

    global ACTIVE_DEVICE

    ACTIVE_DEVICE = select_device()

    if not WORLD_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Missing YOLO-World weights: {WORLD_MODEL_PATH}"
        )

    if ENABLE_COCO_FALLBACK and not COCO_MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Missing YOLO26n weights: {COCO_MODEL_PATH}"
        )

    print("\n[AI] Loading YOLO-World...")

    world_model = YOLOWorld(
        str(WORLD_MODEL_PATH)
    )

    world_model.set_classes(WORLD_PROMPTS)

    print(
        f"[AI] YOLO-World loaded with "
        f"{len(WORLD_PROMPTS)} prompt phrases."
    )

    coco_model = None

    if ENABLE_COCO_FALLBACK:

        print("[AI] Loading YOLO26n...")

        coco_model = YOLO(
            str(COCO_MODEL_PATH)
        )

        print("[AI] YOLO26n loaded.")

    print("[AI] Device:", ACTIVE_DEVICE)

    if GPU_WARMUP and ACTIVE_DEVICE != "cpu":
        try:
            import numpy as np
            warmup_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            print("[AI] Warming up YOLO models on the GPU...")
            world_model.predict(
                source=warmup_frame, imgsz=WORLD_IMAGE_SIZE,
                device=ACTIVE_DEVICE,
                half=USE_HALF_PRECISION, verbose=False
            )
            if coco_model is not None:
                coco_model.predict(
                    source=warmup_frame, imgsz=COCO_IMAGE_SIZE,
                    device=ACTIVE_DEVICE,
                    half=USE_HALF_PRECISION, verbose=False
                )
            print("[AI] GPU warmup complete.")
        except Exception as error:
            print("[AI] GPU warmup skipped:", error)

    return world_model, coco_model, ACTIVE_DEVICE


# ============================================================
# 8. SENSOR FUNCTIONS
# ============================================================

def update_sensor(angle, distance):

    global sensor_angle
    global sensor_distance
    global sensor_last_update

    with sensor_lock:

        sensor_angle = int(angle)

        sensor_distance = float(distance)

        sensor_last_update = time.time()


def get_sensor_data():

    with sensor_lock:

        angle = sensor_angle

        distance = sensor_distance

        updated = sensor_last_update

    if updated == 0:
        return angle, -1.0

    if time.time() - updated > SENSOR_STALE_SECONDS:
        return angle, -1.0

    return angle, distance


def calculate_threat(distance):

    if distance < 0:
        return "UNKNOWN"

    if distance <= HIGH_DISTANCE_CM:
        return "HIGH"

    if distance <= MEDIUM_DISTANCE_CM:
        return "MEDIUM"

    return "LOW"


def get_radar_proximity(distance):

    if distance < 0:
        return "UNKNOWN"

    if distance <= NEAR_RADAR_CM:
        return "NEAR"

    return "NORMAL"


# ============================================================
# 9. ARDUINO CONNECTION
# ============================================================

def connect_arduino():

    if not ARDUINO_ENABLED:
        return None

    if not SERIAL_AVAILABLE:

        print(
            "[ARDUINO] PySerial unavailable. "
            "Running without distance sensor."
        )

        return None

    try:

        print(f"[ARDUINO] Connecting to {ARDUINO_PORT}...")

        connection = serial.Serial(
            ARDUINO_PORT,
            ARDUINO_BAUD,
            timeout=ARDUINO_TIMEOUT
        )

        time.sleep(2)

        connection.reset_input_buffer()

        print("[ARDUINO] Connected.")

        return connection

    except Exception as error:

        print("[ARDUINO] Connection error:", error)

        return None


def arduino_reader(connection):

    print("[ARDUINO] Reading HC-SR04 data...")

    while not stop_event.is_set():

        try:

            raw = connection.read_until(b".")

            if not raw or not raw.endswith(b"."):
                continue

            packet = raw[:-1].decode(
                "utf-8",
                errors="ignore"
            ).strip()

            packet = packet.replace("\r", "")
            packet = packet.replace("\n", "")

            parts = packet.split(",")

            if len(parts) != 2:
                continue

            angle = int(float(parts[0].strip()))

            distance = float(parts[1].strip())

            if not 0 <= angle <= 180:
                continue

            if distance == -1 or 2 <= distance <= 400:

                update_sensor(angle, distance)

        except (ValueError, UnicodeDecodeError):

            continue

        except Exception as error:

            if not stop_event.is_set():
                print("[ARDUINO] Reader error:", error)

            break


# ============================================================
# 10. LAPTOP WEBCAM
# ============================================================

def open_laptop_camera():

    backends = [

        ("DirectShow", cv2.CAP_DSHOW),

        ("Media Foundation", cv2.CAP_MSMF),

        ("Default", cv2.CAP_ANY)

    ]

    for backend_name, backend in backends:

        print(
            f"[CAMERA] Trying index {CAMERA_INDEX} "
            f"({backend_name})..."
        )

        camera = cv2.VideoCapture(
            CAMERA_INDEX,
            backend
        )

        if not camera.isOpened():

            camera.release()

            continue

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            CAMERA_WIDTH
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            CAMERA_HEIGHT
        )

        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # MJPG can reduce USB bandwidth on many laptop webcams; unsupported
        # cameras simply ignore this request.
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FPS, 30)

        for _ in range(15):

            if stop_event.is_set():

                camera.release()

                return None

            success, frame = camera.read()

            if success and frame is not None:

                height, width = frame.shape[:2]

                print(
                    f"[CAMERA] Connected: {width}x{height}"
                )

                return camera

            time.sleep(0.1)

        camera.release()

    raise RuntimeError(
        "Laptop webcam index 0 could not be opened. "
        "Check Windows camera permissions."
    )


# ============================================================
# 11. IOU CALCULATION
# ============================================================

def calculate_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a

    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)

    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)

    iy2 = min(ay2, by2)

    intersection = (

        max(0, ix2 - ix1) *

        max(0, iy2 - iy1)

    )

    area_a = (

        max(0, ax2 - ax1) *

        max(0, ay2 - ay1)

    )

    area_b = (

        max(0, bx2 - bx1) *

        max(0, by2 - by1)

    )

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ============================================================
# 12. CAMERA PROXIMITY ESTIMATION
# ============================================================

def is_near_camera(box, frame_shape):

    height, width = frame_shape[:2]

    frame_area = max(1, width * height)

    x1, y1, x2, y2 = box

    object_width = max(0, x2 - x1)

    object_height = max(0, y2 - y1)

    object_area = object_width * object_height

    area_ratio = object_area / frame_area

    return area_ratio >= NEAR_CAMERA_AREA_RATIO


# ============================================================
# 13. YOLO-WORLD DETECTION
# ============================================================

def extract_world_detections(result):

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:

        class_id = int(box.cls[0].item())

        confidence = float(box.conf[0].item())

        label = PROMPT_TO_PROJECT_LABEL.get(class_id)

        if label is None:
            continue

        threshold = CLASS_CONFIDENCE.get(
            label,
            WORLD_MIN_CONFIDENCE
        )

        if confidence < threshold:
            continue

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0].tolist()
        )

        detections.append({

            "label": label,

            "raw_name": "",

            "confidence": confidence,

            "box": (x1, y1, x2, y2),

            "source": "world"

        })

    return detections


def predict_world(model, frame, device):

    result = model.predict(

        source=frame,

        conf=WORLD_MIN_CONFIDENCE,

        imgsz=WORLD_IMAGE_SIZE,

        iou=NMS_IOU,

        max_det=MAX_DETECTIONS,

        device=device,

        half=(USE_HALF_PRECISION and str(device) != "cpu"),

        verbose=False

    )[0]

    return extract_world_detections(result)


# ============================================================
# 14. YOLO26 UNKNOWN DETECTION
# ============================================================

def extract_coco_detections(result, model):

    detections = []

    if result.boxes is None:
        return detections

    for box in result.boxes:

        class_id = int(box.cls[0].item())

        confidence = float(box.conf[0].item())

        original_name = str(
            model.names[class_id]
        ).strip()

        class_name = original_name.casefold()

        label = COCO_TARGET_MAP.get(
            class_name,
            "UNKNOWN"
        )

        if label == "UNKNOWN":

            threshold = UNKNOWN_THRESHOLD

        else:

            threshold = max(
                COCO_CONFIDENCE,
                CLASS_CONFIDENCE.get(label, COCO_CONFIDENCE)
            )

        if confidence < threshold:
            continue

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0].tolist()
        )

        detections.append({

            "label": label,

            "raw_name": (
                original_name
                if label == "UNKNOWN"
                else ""
            ),

            "confidence": confidence,

            "box": (x1, y1, x2, y2),

            "source": "coco"

        })

    return detections


def predict_coco(model, frame, device):

    result = model.predict(

        source=frame,

        conf=min(COCO_CONFIDENCE, UNKNOWN_CONFIDENCE),

        imgsz=COCO_IMAGE_SIZE,

        iou=NMS_IOU,

        max_det=MAX_DETECTIONS,

        device=device,

        half=(USE_HALF_PRECISION and str(device) != "cpu"),

        verbose=False

    )[0]

    return extract_coco_detections(
        result,
        model
    )


# ============================================================
# 15. MERGE KNOWN AND UNKNOWN DETECTIONS
# ============================================================

def merge_detections(detections):

    # Known project classes are processed before UNKNOWN.

    ordered = sorted(

        detections,

        key=lambda item: (

            item["label"] == "UNKNOWN",

            -item["confidence"]

        )

    )

    kept = []

    for candidate in ordered:

        duplicate_index = None

        overlap_value = 0.0

        for index, existing in enumerate(kept):

            overlap = calculate_iou(
                candidate["box"],
                existing["box"]
            )

            if overlap >= DUPLICATE_IOU:

                duplicate_index = index

                overlap_value = overlap

                break

        if duplicate_index is None:

            kept.append(candidate)

            continue

        existing = kept[duplicate_index]

        # A known project object takes priority over
        # an overlapping UNKNOWN detection.

        if (
            existing["label"] != "UNKNOWN"
            and candidate["label"] == "UNKNOWN"
            and overlap_value >= 0.45
        ):

            continue

        if (
            existing["label"] == "UNKNOWN"
            and candidate["label"] != "UNKNOWN"
            and overlap_value >= 0.45
        ):

            kept[duplicate_index] = candidate

            continue

        # Same target category: keep higher confidence.

        if candidate["label"] == existing["label"]:

            if candidate["label"] != "UNKNOWN":

                if candidate["confidence"] > existing["confidence"]:

                    kept[duplicate_index] = candidate

                continue

            # Same UNKNOWN class, such as two overlapping
            # predictions for a dog.

            if (
                candidate.get("raw_name", "").casefold()
                == existing.get("raw_name", "").casefold()
            ):

                if candidate["confidence"] > existing["confidence"]:

                    kept[duplicate_index] = candidate

                continue

        # Two different recognized target objects can
        # legitimately overlap, e.g. a person carrying a bag.

        if (
            existing["label"] != "UNKNOWN"
            and candidate["label"] != "UNKNOWN"
        ):

            if overlap_value >= 0.90:

                if candidate["confidence"] > existing["confidence"]:

                    kept[duplicate_index] = candidate

            else:

                kept.append(candidate)

            continue

        # Two different unknown predictions for nearly the
        # same region: retain the stronger prediction.

        if overlap_value >= 0.80:

            if candidate["confidence"] > existing["confidence"]:

                kept[duplicate_index] = candidate

        else:

            kept.append(candidate)

    return kept


# ============================================================
# 16. MAXIMUM OBJECT LIMIT
# ============================================================

def limit_objects(detections):

    # Known labels have priority.
    # Higher-confidence detections appear first.

    ordered = sorted(

        detections,

        key=lambda item: (

            item["label"] == "UNKNOWN",

            -item["confidence"]

        )

    )

    return ordered[:MAX_OBJECTS_PER_FRAME]


# ============================================================
# 17. TEMPORAL OBJECT TRACKING
# ============================================================

class TemporalConfirmer:

    def __init__(self):

        self.tracks = []

        self.next_id = 0

    @staticmethod
    def identity(detection):

        if detection["label"] == "UNKNOWN":

            return (

                detection["label"],

                detection.get("raw_name", "").casefold()

            )

        return (detection["label"], "")

    def update(self, detections, now):

        self.tracks = [

            track for track in self.tracks

            if now - track["last_seen"] <= TRACK_MAX_AGE_SECONDS

        ]

        matched_ids = set()

        for detection in detections:

            best_track = None

            best_iou = 0.0

            for track in self.tracks:

                if track["id"] in matched_ids:
                    continue

                if track["identity"] != self.identity(detection):
                    continue

                overlap = calculate_iou(
                    track["box"],
                    detection["box"]
                )

                if (
                    overlap >= TRACK_IOU_THRESHOLD
                    and overlap > best_iou
                ):

                    best_iou = overlap

                    best_track = track

            if best_track is None:

                self.next_id += 1

                best_track = {

                    "id": self.next_id,

                    "identity": self.identity(detection),

                    "label": detection["label"],

                    "raw_name": detection.get("raw_name", ""),

                    "box": detection["box"],

                    "confidence": detection["confidence"],

                    "hits": 1,

                    "last_seen": now,

                    "source": detection["source"]

                }

                self.tracks.append(best_track)

            else:

                best_track["hits"] += 1

                best_track["box"] = detection["box"]

                best_track["confidence"] = max(

                    best_track["confidence"],

                    detection["confidence"]

                )

                best_track["last_seen"] = now

                best_track["source"] = detection["source"]

            matched_ids.add(best_track["id"])

        return self.get_confirmed(now)

    def get_confirmed(self, now):

        confirmed = []

        for track in self.tracks:

            age = now - track["last_seen"]

            if (

                track["hits"] >= TRACK_CONFIRM_HITS

                and age <= TRACK_DISPLAY_HOLD_SECONDS

            ):

                confirmed.append({

                    "id": track["id"],

                    "label": track["label"],

                    "raw_name": track["raw_name"],

                    "confidence": track["confidence"],

                    "box": track["box"],

                    "source": track["source"]

                })

        return confirmed


# ============================================================
# 18. CSV LOG INITIALIZATION
# ============================================================

def initialize_log_file():

    if not LOG_FILE.exists() or LOG_FILE.stat().st_size == 0:

        with LOG_FILE.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            csv.writer(file).writerow(CSV_HEADERS)

        return

    try:

        with LOG_FILE.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            existing_header = next(
                csv.reader(file),
                []
            )

        if existing_header == CSV_HEADERS:
            return

        # Preserve the previous CSV with a timestamped backup.

        suffix = datetime.now().strftime("%Y%m%d_%H%M%S")

        backup = LOG_FILE.with_name(
            f"detection_logs_backup_{suffix}.csv"
        )

        LOG_FILE.replace(backup)

        with LOG_FILE.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            csv.writer(file).writerow(CSV_HEADERS)

        print("[LOG] Previous CSV backed up to:", backup)

    except (OSError, csv.Error) as error:

        print("[LOG ERROR]", error)


# ============================================================
# 19. LOG EACH TRACK
# ============================================================

def record_detection(
    detection,
    distance,
    angle,
    threat,
    camera_proximity,
    radar_proximity
):

    label = detection["label"]

    confidence = detection["confidence"]

    track_id = detection["id"]

    if label == "UNKNOWN":

        display_label = (
            "UNKNOWN: "
            + detection.get("raw_name", "unrecognized")
        )

    else:

        display_label = label

    now = time.monotonic()

    # Each tracked object gets a separate log key.
    log_key = (track_id, label)

    if (
        now - last_logged_at.get(log_key, 0.0)
        < LOG_INTERVAL_SECONDS
    ):

        return

    last_logged_at[log_key] = now

    row = [

        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        display_label,

        f"{confidence:.1%}",

        f"{distance:.1f} cm" if distance >= 0 else "Unavailable",

        angle,

        threat,

        camera_proximity,

        radar_proximity

    ]

    log_queue.put(row)


def log_writer():

    initialize_log_file()

    while not stop_event.is_set() or not log_queue.empty():

        try:

            row = log_queue.get(timeout=0.25)

        except queue.Empty:

            continue

        try:

            with LOG_FILE.open(
                "a",
                newline="",
                encoding="utf-8"
            ) as file:

                csv.writer(file).writerow(row)

            ui_queue.put(("new_record", row))

        except OSError as error:

            print("[LOG ERROR]", error)

        finally:

            log_queue.task_done()


# ============================================================
# 20. DETECTION RECORDS WINDOW
# ============================================================

class DetectionRecordsWindow:

    def __init__(self, root):

        self.root = root

        root.title("AI Radar - Detection Records")

        root.geometry("1320x620")

        root.minsize(950, 450)

        self.search_var = tk.StringVar()

        self.status_var = tk.StringVar(
            value=f"Log file: {LOG_FILE}"
        )

        self.count_var = tk.StringVar(
            value="Records: 0"
        )

        self.all_rows = []

        self.build_interface()

        self.load_existing_records()

        root.after(
            250,
            self.process_ui_queue
        )

    def build_interface(self):

        top = ttk.Frame(
            self.root,
            padding=12
        )

        top.pack(fill="x")

        ttk.Label(
            top,
            text="AI RADAR - DETECTION RECORDS",
            font=("Segoe UI", 16, "bold")
        ).pack(side="left")

        controls = ttk.Frame(
            self.root,
            padding=(12, 0, 12, 10)
        )

        controls.pack(fill="x")

        ttk.Label(
            controls,
            text="Search object:"
        ).pack(side="left")

        search = ttk.Entry(
            controls,
            textvariable=self.search_var,
            width=25
        )

        search.pack(side="left", padx=8)

        search.bind(
            "<KeyRelease>",
            lambda event: self.rebuild_table()
        )

        ttk.Button(
            controls,
            text="Refresh",
            command=self.load_existing_records
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="Open CSV",
            command=self.open_csv
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="Export Copy",
            command=self.export_csv
        ).pack(side="left", padx=4)

        ttk.Button(
            controls,
            text="Clear Table View",
            command=self.clear_table_view
        ).pack(side="left", padx=4)

        table_frame = ttk.Frame(
            self.root,
            padding=(12, 0, 12, 8)
        )

        table_frame.pack(
            fill="both",
            expand=True
        )

        columns = (

            "timestamp",

            "object",

            "confidence",

            "distance",

            "angle",

            "threat",

            "camera",

            "radar"

        )

        self.tree = ttk.Treeview(
            table_frame,
            columns=columns,
            show="headings",
            height=16
        )

        headings = {

            "timestamp": ("Timestamp", 155),

            "object": ("Detected Object", 155),

            "confidence": ("AI Confidence", 105),

            "distance": ("HC-SR04 Distance", 160),

            "angle": ("Servo Angle", 90),

            "threat": ("Threat", 85),

            "camera": ("Camera Proximity", 125),

            "radar": ("Radar Proximity", 120)

        }

        for column, (heading, width) in headings.items():

            self.tree.heading(
                column,
                text=heading
            )

            self.tree.column(
                column,
                width=width,
                minwidth=75,
                anchor="center"
            )

        vertical = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.tree.yview
        )

        horizontal = ttk.Scrollbar(
            table_frame,
            orient="horizontal",
            command=self.tree.xview
        )

        self.tree.configure(
            yscrollcommand=vertical.set,
            xscrollcommand=horizontal.set
        )

        self.tree.grid(
            row=0,
            column=0,
            sticky="nsew"
        )

        vertical.grid(
            row=0,
            column=1,
            sticky="ns"
        )

        horizontal.grid(
            row=1,
            column=0,
            sticky="ew"
        )

        table_frame.rowconfigure(
            0,
            weight=1
        )

        table_frame.columnconfigure(
            0,
            weight=1
        )

        bottom = ttk.Frame(
            self.root,
            padding=12
        )

        bottom.pack(fill="x")

        ttk.Label(
            bottom,
            textvariable=self.status_var
        ).pack(side="left")

        ttk.Label(
            bottom,
            textvariable=self.count_var,
            font=("Segoe UI", 10, "bold")
        ).pack(side="right")

    def rebuild_table(self):

        for item in self.tree.get_children():
            self.tree.delete(item)

        query = self.search_var.get().strip().casefold()

        visible = 0

        for row in self.all_rows:

            if query and query not in str(row[1]).casefold():
                continue

            self.tree.insert(
                "",
                "end",
                values=tuple(row[:8])
            )

            visible += 1

        self.count_var.set(
            f"Visible records: {visible}"
        )

    def load_existing_records(self):

        initialize_log_file()

        self.all_rows = []

        try:

            with LOG_FILE.open(
                "r",
                newline="",
                encoding="utf-8"
            ) as file:

                reader = csv.reader(file)

                next(reader, None)

                for row in reader:

                    if len(row) >= 8:
                        self.all_rows.append(row)

            self.rebuild_table()

            self.status_var.set(
                f"Loaded records from {LOG_FILE}"
            )

        except (OSError, csv.Error) as error:

            messagebox.showerror(
                "Log error",
                str(error)
            )

    def process_ui_queue(self):

        try:

            while True:

                message_type, row = ui_queue.get_nowait()

                if message_type == "new_record":

                    self.all_rows.append(row)

                    self.rebuild_table()

                    self.tree.yview_moveto(1.0)

                elif message_type == "error":

                    messagebox.showerror(
                        "AI Radar Error",
                        row
                    )

        except queue.Empty:

            pass

        try:

            if self.root.winfo_exists():

                self.root.after(
                    250,
                    self.process_ui_queue
                )

        except tk.TclError:

            pass

    def open_csv(self):

        try:

            os.startfile(
                str(LOG_FILE.resolve())
            )

        except (OSError, AttributeError) as error:

            messagebox.showerror(
                "Open CSV",
                str(error)
            )

    def export_csv(self):

        destination = filedialog.asksaveasfilename(

            defaultextension=".csv",

            filetypes=[("CSV files", "*.csv")],

            initialfile="ai_radar_detection_export.csv"

        )

        if not destination:
            return

        try:

            with LOG_FILE.open(
                "r",
                newline="",
                encoding="utf-8"
            ) as source:

                content = source.read()

            with open(
                destination,
                "w",
                newline="",
                encoding="utf-8"
            ) as target:

                target.write(content)

            messagebox.showinfo(
                "Export complete",
                f"Saved to:\n{destination}"
            )

        except OSError as error:

            messagebox.showerror(
                "Export error",
                str(error)
            )

    def clear_table_view(self):

        self.all_rows = []

        self.rebuild_table()

        self.status_var.set(
            "Table view cleared. CSV history is unchanged."
        )


# ============================================================
# 21. PROCESSING TCP CONNECTION
# ============================================================

def connect_to_processing():

    global processing_socket
    global last_processing_attempt

    if not PROCESSING_ENABLED:
        return None

    with processing_lock:

        if processing_socket is not None:
            return processing_socket

        if time.time() - last_processing_attempt < 2:
            return None

        last_processing_attempt = time.time()

        try:

            connection = socket.socket(
                socket.AF_INET,
                socket.SOCK_STREAM
            )

            connection.settimeout(0.5)

            connection.connect(
                (PROCESSING_HOST, PROCESSING_PORT)
            )

            connection.settimeout(0.5)

            processing_socket = connection

            print("[PROCESSING] Connected.")

            return processing_socket

        except OSError:

            return None


def send_to_processing(
    angle,
    distance,
    alert,
    label,
    confidence
):

    global processing_socket

    if connect_to_processing() is None:
        return

    safe_label = (

        str(label)

        .replace(",", "_")

        .replace("\n", " ")

        .replace("\r", " ")

    )

    packet = (

        f"{angle},{distance:.1f},{alert},"

        f"{safe_label},{confidence:.3f}\n"

    )

    with processing_lock:

        try:

            if processing_socket is not None:

                processing_socket.sendall(
                    packet.encode("utf-8")
                )

        except OSError as error:

            print("[PROCESSING] Connection lost:", error)

            try:

                processing_socket.close()

            except OSError:

                pass

            processing_socket = None


# ============================================================
# 22. DISPLAY FUNCTIONS
# ============================================================

def draw_label(
    frame,
    text,
    x,
    y,
    color
):

    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = 0.50

    thickness = 2

    (tw, th), baseline = cv2.getTextSize(
        text,
        font,
        scale,
        thickness
    )

    x = max(
        0,
        min(x, frame.shape[1] - tw - 10)
    )

    y = max(
        th + 12,
        min(y, frame.shape[0] - baseline - 2)
    )

    cv2.rectangle(
        frame,
        (x, y - th - 8),
        (x + tw + 8, y + baseline),
        (15, 15, 15),
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 4, y - 3),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def draw_detections(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection["box"]
        )

        label = detection["label"]

        confidence = detection["confidence"]

        near_camera = is_near_camera(
            detection["box"],
            frame.shape
        )

        detection["near_camera"] = near_camera

        if label == "UNKNOWN":

            color = (180, 180, 180)

            raw_name = detection.get(
                "raw_name",
                "unrecognized"
            )

            display_label = f"UNKNOWN OBJECT ({raw_name})"

        else:

            color = (40, 220, 40)

            display_label = label

        # Orange indicates an apparently large/near camera object.

        if near_camera:

            color = (0, 165, 255)

            proximity_text = "NEAR CAMERA"

        else:

            proximity_text = "CAMERA NORMAL"

        text = (
            f"{display_label} | {confidence:.0%} | "
            f"{proximity_text}"
        )

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        draw_label(
            frame,
            text,
            x1,
            y1,
            color
        )


def draw_unknown_panel(frame, detections):
    """Draw a dedicated panel for objects outside project target classes."""
    unknown_items = [
        item for item in detections
        if item.get("label") == "UNKNOWN"
    ]

    height, width = frame.shape[:2]
    panel_width = min(245, max(180, width // 3))
    x1 = max(5, width - panel_width - 10)
    y1 = 140
    visible_items = unknown_items[:6]
    panel_height = 48 + max(1, len(visible_items)) * 25
    y2 = min(height - 45, y1 + panel_height)

    overlay = frame.copy()
    cv2.rectangle(
        overlay, (x1, y1), (width - 10, y2),
        (25, 25, 25), -1
    )
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    cv2.rectangle(
        frame, (x1, y1), (width - 10, y2),
        (180, 180, 180), 1
    )
    cv2.putText(
        frame, f"UNKNOWN OBJECTS: {len(unknown_items)}",
        (x1 + 8, y1 + 22), cv2.FONT_HERSHEY_SIMPLEX,
        0.48, (180, 220, 255), 1, cv2.LINE_AA
    )

    if not visible_items:
        lines = ["None detected"]
    else:
        lines = [
            f"{item.get('raw_name') or 'Unrecognized'} "
            f"{item.get('confidence', 0.0):.0%}"
            for item in visible_items
        ]

    for index, line in enumerate(lines):
        y = y1 + 46 + index * 25
        if y >= y2 - 4:
            break
        cv2.putText(
            frame, line[:28], (x1 + 8, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43,
            (220, 220, 220), 1, cv2.LINE_AA
        )


def draw_status(
    frame,
    distance,
    angle,
    threat,
    known_count,
    unknown_count,
    fps
):

    height, width = frame.shape[:2]

    cv2.rectangle(
        frame,
        (0, 0),
        (width, 130),
        (15, 15, 15),
        -1
    )

    colors = {

        "HIGH": (0, 0, 255),

        "MEDIUM": (0, 165, 255),

        "LOW": (0, 220, 0),

        "UNKNOWN": (180, 180, 180)

    }

    if distance >= 0:

        distance_text = (
            f"HC-SR04: {distance:.1f} cm"
        )

        radar_proximity = get_radar_proximity(distance)

        if radar_proximity == "NEAR":

            radar_text = (
                f"RADAR: NEAR (<={NEAR_RADAR_CM:.0f} cm)"
            )

        else:

            radar_text = "RADAR: NORMAL"

    else:

        distance_text = "HC-SR04: UNAVAILABLE"

        radar_text = "RADAR: UNKNOWN"

    cv2.putText(
        frame,
        f"THREAT: {threat}",
        (15, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        colors.get(threat, (255, 255, 255)),
        2
    )

    cv2.putText(
        frame,
        distance_text,
        (15, 57),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 255),
        2
    )

    radar_color = (
        (0, 165, 255)
        if distance >= 0 and distance <= NEAR_RADAR_CM
        else (0, 220, 0)
        if distance >= 0
        else (180, 180, 180)
    )

    cv2.putText(
        frame,
        radar_text,
        (15, 87),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        radar_color,
        2
    )

    cv2.putText(
        frame,
        f"KNOWN: {known_count} | UNKNOWN OBJECTS: {unknown_count} | FPS: {fps:.1f}",
        (15, 117),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        f"SERVO ANGLE: {angle} deg",
        (15, height - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )


# ============================================================
# 23. MAIN AI WORKER
# ============================================================

def ai_video_worker():

    global processing_socket

    camera = None

    arduino_connection = None

    arduino_thread = None
    inference_executor = None
    inference_future = None
    camera_thread = None

    confirmer = TemporalConfirmer()

    try:

        world_model, coco_model, device = load_models()

        if stop_event.is_set():
            return

        # Optional Arduino connection.

        arduino_connection = connect_arduino()

        if arduino_connection is not None:

            arduino_thread = threading.Thread(

                target=arduino_reader,

                args=(arduino_connection,),

                daemon=True,

                name="ArduinoReader"

            )

            arduino_thread.start()

        # Laptop webcam.

        camera = open_laptop_camera()

        if camera is None or stop_event.is_set():
            return

        global latest_camera_frame
        with camera_frame_lock:
            latest_camera_frame = None

        camera_thread = threading.Thread(
            target=camera_capture_worker,
            args=(camera,),
            daemon=True,
            name="CameraCapture"
        )
        camera_thread.start()

        inference_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="RadarAI"
        )

        def inference_job(inference_frame, run_world, run_coco):
            world_result = None
            coco_result = None

            if run_world:
                world_result = predict_world(
                    world_model, inference_frame, device
                )

            if run_coco and coco_model is not None:
                coco_result = predict_coco(
                    coco_model, inference_frame, device
                )

            return world_result, coco_result

        print("\n[SYSTEM] AI RADAR RUNNING.")
        print("[SYSTEM] Camera capture separated from AI processing.")
        print(f"[SYSTEM] Inference device: {device}")
        print(f"[SYSTEM] FP16 enabled: {USE_HALF_PRECISION and str(device) != 'cpu'}")
        print(f"[SYSTEM] Camera mode: {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ up to 30 FPS")

        print("[SYSTEM] UNKNOWN detection enabled (COCO-trained classes only).")
        print(f"[SYSTEM] YOLO-World minimum confidence: {WORLD_MIN_CONFIDENCE:.0%}")
        print(f"[SYSTEM] COCO target confidence: {COCO_CONFIDENCE:.0%}")
        print(f"[SYSTEM] UNKNOWN confidence: {UNKNOWN_CONFIDENCE:.0%}")
        print(f"[SYSTEM] Track confirmation: {TRACK_CONFIRM_HITS} detections")
        print(
            "[SYSTEM] Maximum objects:",
            MAX_OBJECTS_PER_FRAME
        )

        print(
            f"[SYSTEM] Camera-near area ratio: "
            f"{NEAR_CAMERA_AREA_RATIO:.0%}"
        )

        print(
            f"[SYSTEM] Radar-near threshold: "
            f"{NEAR_RADAR_CM:.0f} cm"
        )

        print("[SYSTEM] Press Q or ESC to stop.")

        confirmed_detections = []

        frame_count = 0

        last_world_frame = -1

        last_coco_frame = -1

        previous_time = time.monotonic()

        last_processing_time = 0.0

        smoothed_fps = 0.0

        while not stop_event.is_set():

            frame = get_latest_camera_frame()

            if frame is None:
                time.sleep(0.005)
                continue

            frame_count += 1

            now = time.monotonic()

            # ------------------------------------------------
            # ASYNCHRONOUS AI INFERENCE
            # The display loop keeps using fresh camera frames while
            # the models process a separate frame in the background.
            # ------------------------------------------------

            if inference_future is not None and inference_future.done():
                try:
                    world_result, coco_result = inference_future.result()

                    # Only use predictions made on this inference frame.
                    # Reusing old cached detections can make disappeared objects
                    # look continuously present and inflate track confirmations.
                    fresh_detections = (world_result or []) + (coco_result or [])
                    combined = merge_detections(fresh_detections)
                    limited = limit_objects(combined)
                    confirmed_detections = confirmer.update(
                        limited, now
                    )

                except Exception as error:
                    print("[AI] Background inference error:", error)

                inference_future = None

            if inference_future is None:
                run_world = (
                    last_world_frame < 0
                    or frame_count - last_world_frame
                    >= WORLD_INFERENCE_INTERVAL
                )
                run_coco = (
                    coco_model is not None
                    and (
                        last_coco_frame < 0
                        or frame_count - last_coco_frame
                        >= COCO_INFERENCE_INTERVAL
                    )
                )

                if run_world or run_coco:
                    inference_frame = frame.copy()
                    inference_future = inference_executor.submit(
                        inference_job,
                        inference_frame,
                        run_world,
                        run_coco
                    )

                    if run_world:
                        last_world_frame = frame_count
                    if run_coco:
                        last_coco_frame = frame_count

            if inference_future is None:
                confirmed_detections = confirmer.get_confirmed(now)

            # Reapply the display limit.
            confirmed_detections = limit_objects(
                confirmed_detections
            )

            # ------------------------------------------------
            # RADAR SENSOR
            # ------------------------------------------------

            angle, distance = get_sensor_data()

            threat = calculate_threat(distance)

            radar_proximity = get_radar_proximity(distance)

            # ------------------------------------------------
            # DRAW OBJECTS AND LOG EACH TRACK
            # ------------------------------------------------

            draw_detections(
                frame,
                confirmed_detections
            )
            draw_unknown_panel(
                frame,
                confirmed_detections
            )

            for detection in confirmed_detections:

                camera_proximity = (
                    "NEAR"
                    if detection.get("near_camera", False)
                    else "NORMAL"
                )

                record_detection(
                    detection,
                    distance,
                    angle,
                    threat,
                    camera_proximity,
                    radar_proximity
                )

            # ------------------------------------------------
            # BEST OBJECT
            # ------------------------------------------------

            if confirmed_detections:

                best = max(

                    confirmed_detections,

                    key=lambda item: (

                        item["label"] != "UNKNOWN",

                        item["confidence"]

                    )

                )

                if best["label"] == "UNKNOWN":

                    best_label = (
                        "UNKNOWN: "
                        + best.get("raw_name", "unrecognized")
                    )

                else:

                    best_label = best["label"]

                best_confidence = best["confidence"]

            else:

                best_label = "No object detected"

                best_confidence = 0.0

            # ------------------------------------------------
            # FPS
            # ------------------------------------------------

            elapsed = max(
                now - previous_time,
                0.000001
            )

            instant_fps = 1.0 / elapsed

            smoothed_fps = (
                instant_fps
                if smoothed_fps == 0
                else 0.85 * smoothed_fps
                + 0.15 * instant_fps
            )

            previous_time = now

            # ------------------------------------------------
            # DISPLAY
            # ------------------------------------------------

            known_count = sum(
                1 for item in confirmed_detections
                if item["label"] != "UNKNOWN"
            )
            unknown_count = sum(
                1 for item in confirmed_detections
                if item["label"] == "UNKNOWN"
            )

            draw_status(
                frame,
                distance,
                angle,
                threat,
                known_count,
                unknown_count,
                smoothed_fps
            )

            cv2.putText(
                frame,
                f"BEST OBJECT: {best_label} "
                f"({best_confidence:.0%})",
                (15, 157),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "GREEN = KNOWN | GREY = UNKNOWN OBJECT | ORANGE = NEAR CAMERA",
                (15, frame.shape[0] - 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 220, 255),
                1
            )

            cv2.imshow(
                "AI Radar - Unknown and Proximity Detection",
                frame
            )

            # ------------------------------------------------
            # PROCESSING CONNECTION
            # ------------------------------------------------

            if now - last_processing_time >= 0.1:

                send_to_processing(
                    angle,
                    distance,
                    threat,
                    best_label,
                    best_confidence
                )

                last_processing_time = now

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    except Exception as error:

        print("[SYSTEM ERROR]", repr(error))

        ui_queue.put(
            ("error", str(error))
        )

    finally:

        stop_event.set()

        if inference_executor is not None:
            try:
                inference_executor.shutdown(
                    wait=False,
                    cancel_futures=True
                )
            except Exception:
                pass

        if camera_thread is not None:
            camera_thread.join(timeout=1.0)

        if camera is not None:

            try:
                camera.release()
            except Exception:
                pass

        if arduino_thread is not None:

            arduino_thread.join(timeout=2.0)

        if arduino_connection is not None:

            try:

                if arduino_connection.is_open:
                    arduino_connection.close()

            except Exception:
                pass

        with processing_lock:

            if processing_socket is not None:

                try:
                    processing_socket.close()
                except OSError:
                    pass

                processing_socket = None

        try:

            cv2.destroyAllWindows()

        except cv2.error:

            pass

        print("[SYSTEM] AI RADAR STOPPED.")


# ============================================================
# 24. APPLICATION ENTRY POINT
# ============================================================

def main():

    initialize_log_file()

    logger = threading.Thread(

        target=log_writer,

        daemon=True,

        name="CSVLogWriter"

    )

    logger.start()

    root = tk.Tk()

    DetectionRecordsWindow(root)

    worker = threading.Thread(

        target=ai_video_worker,

        daemon=True,

        name="AIRadarWorker"

    )

    worker.start()

    def on_close():

        stop_event.set()

        try:
            root.destroy()

        except tk.TclError:
            pass

    root.protocol(
        "WM_DELETE_WINDOW",
        on_close
    )

    try:

        root.mainloop()

    finally:

        stop_event.set()

        worker.join(timeout=5.0)

        logger.join(timeout=3.0)

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


if __name__ == "__main__":

    main()
