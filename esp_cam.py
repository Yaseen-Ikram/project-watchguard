import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import socket
import threading
import time
import urllib.request
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import torch
    torch.set_num_threads(2)
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except ImportError:
    DEVICE = "cpu"

cv2.setUseOptimized(True)
cv2.setNumThreads(2)

# ==============================================================================
# 1. CONFIGURATION & LIVE TUNABLE STATE
# ==============================================================================
ESP32_IP = "192.168.137.93"
ESP32_PORT = 81
AUTO_DISCOVER_IP = True
WEBCAM_INDEX = 0

FRAMESIZE_OPTIONS = [
    (5, "QVGA 320x240"),
    (6, "CIF 400x296"),
    (8, "VGA 640x480"),
]

ROTATION_OPTIONS = [
    ("90 CW", cv2.ROTATE_90_CLOCKWISE),
    ("90 CCW", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ("180", cv2.ROTATE_180),
    ("0", None),
]

state = {
    "use_esp32": True,
    "hud_on": True,
    "rot_idx": 0,
    "framesize_idx": 0,      # 0 = QVGA (fastest), 1 = CIF, 2 = VGA
    "jpeg_quality": 26,      # 10 (sharp/heavy) .. 58 (fast/compressed)
    "detect_every_n": 4,     # Run Face & Color AI every N frames (1..10)
    "yolo_max_fps": 3,       # Max background YOLO rate (1..15 FPS)
}

INFERENCE_MAX_DIM = 224
YOLO_IMG_SIZE = 224
ATTR_REFRESH_INTERVAL = 36
FACE_MISS_TOLERANCE = 6
BOX_SMOOTHING = 0.65

# Live Activity Event Log
log_lock = threading.Lock()
activity_log = deque(maxlen=3)


def log_event(msg):
    stamp = time.strftime("%H:%M:%S")
    with log_lock:
        activity_log.append(f"{stamp}  {msg}")


log_event("Ready. Press [E] to type IP or [I] to auto-scan.")

# ==============================================================================
# 2. MODEL INITIALIZATION (YuNet Face + GoogleNet Age/Gender + YOLOv8n)
# ==============================================================================
MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "age_googlenet.onnx": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/age_googlenet.onnx",
    "gender_googlenet.onnx": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/gender_googlenet.onnx",
}

print("[INIT] Checking AI models...")
for filename, url in MODELS.items():
    if not os.path.exists(filename):
        print(f"[DOWNLOAD] {filename}...")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp, open(filename, "wb") as out:
            out.write(resp.read())

face_detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (224, 224), 0.6, 0.3, 5000)
age_net = cv2.dnn.readNetFromONNX("age_googlenet.onnx")
gender_net = cv2.dnn.readNetFromONNX("gender_googlenet.onnx")

MODEL_MEAN_VALUES = (104.0, 117.0, 123.0)
AGE_LIST = ["0-2 yrs", "4-6 yrs", "8-12 yrs", "15-20 yrs", "25-32 yrs", "38-43 yrs", "48-53 yrs", "60+ yrs"]
GENDER_LIST = ["Male", "Female"]

# Async Age/Gender Worker
attr_lock = threading.Lock()
cached_age = "--"
cached_gender = "--"
attr_busy = False


def _run_age_gender_async(face_crop):
    global cached_age, cached_gender, attr_busy
    try:
        blob = cv2.dnn.blobFromImage(face_crop, 1.0, (224, 224), MODEL_MEAN_VALUES, swapRB=False)
        gender_net.setInput(blob)
        g = GENDER_LIST[gender_net.forward()[0].argmax()]
        age_net.setInput(blob)
        a = AGE_LIST[age_net.forward()[0].argmax()]
        with attr_lock:
            cached_gender, cached_age = g, a
    except Exception:
        pass
    finally:
        attr_busy = False


yolo_weights = (
    "yolov8n_openvino_model/" if os.path.isdir("yolov8n_openvino_model")
    else ("yolov8n.onnx" if os.path.exists("yolov8n.onnx") else "yolov8n.pt")
)
print(f"[INIT] Loading YOLO ({yolo_weights}) on '{DEVICE}'...")
yolo_model = YOLO(yolo_weights, task="detect")

COL_FACE = (115, 250, 110)
COL_HAIR = (55, 215, 255)
COL_CLOTH = (255, 195, 60)
COL_OBJECT = (240, 130, 255)
COL_WARN = (70, 145, 255)

# ==============================================================================
# 3. NETWORK IP SCANNER, ESP32 HTTP TUNER & ZERO-LAG STREAM READER
# ==============================================================================
ip_scan_busy = False
editing_ip = False
ip_input_buf = ""


def _probe_port(ip, port=81, timeout=0.25):
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return ip
    except Exception:
        return None


def find_esp32_ip(current_ip):
    if _probe_port(current_ip, ESP32_PORT, timeout=0.45):
        return current_ip
    parts = current_ip.split(".")
    prefix = ".".join(parts[:3]) if len(parts) == 4 else "192.168.137"
    candidates = [f"{prefix}.{i}" for i in range(2, 255) if f"{prefix}.{i}" != current_ip]
    with ThreadPoolExecutor(max_workers=64) as pool:
        for res in pool.map(_probe_port, candidates):
            if res is not None:
                return res
    return None


def send_esp32_commands(commands):
    def _worker():
        for var, val in commands:
            try:
                urllib.request.urlopen(f"http://{ESP32_IP}/control?var={var}&val={val}", timeout=0.6).read()
            except Exception:
                pass
    threading.Thread(target=_worker, daemon=True).start()


def apply_all_esp32_settings():
    fs_code = FRAMESIZE_OPTIONS[state["framesize_idx"]][0]
    send_esp32_commands([
        ("face_detect", 0),
        ("face_recognize", 0),
        ("framesize", fs_code),
        ("quality", state["jpeg_quality"]),
        ("xclk", 20),
    ])


class ZeroLagStreamReader:
    def __init__(self):
        self.lock = threading.Lock()
        self.source_gen = 0
        self.frame = None
        self.frame_id = 0
        self.cam_fps = 0.0
        self.last_arrival_ts = 0.0
        self.running = True
        self._active_sock = None
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _kill_socket(self):
        with self.lock:
            sock = self._active_sock
            self._active_sock = None
        if sock is not None:
            for fn in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    fn()
                except Exception:
                    pass

    def reset_stream(self):
        with self.lock:
            self.source_gen += 1
            self.frame = None
            self.cam_fps = 0.0
            self.last_arrival_ts = 0.0
        self._kill_socket()

    def read(self):
        with self.lock:
            return self.frame, self.frame_id, self.cam_fps, self.last_arrival_ts

    def _rotate(self, img):
        rot_code = ROTATION_OPTIONS[state["rot_idx"]][1]
        return cv2.rotate(img, rot_code) if rot_code is not None else img

    def _reader_loop(self):
        global ESP32_IP
        failed_attempts = 0

        while self.running:
            is_esp = state["use_esp32"]
            with self.lock:
                gen = self.source_gen

            if is_esp:
                if AUTO_DISCOVER_IP and failed_attempts >= 2 and not editing_ip:
                    log_event("Auto-scanning subnet for ESP32...")
                    found_ip = find_esp32_ip(ESP32_IP)
                    if found_ip and found_ip != ESP32_IP:
                        ESP32_IP = found_ip
                        log_event(f"ESP32-S3 found at {ESP32_IP}")
                    failed_attempts = 0

                apply_all_esp32_settings()
                buf = bytearray()
                last_arrival = time.perf_counter()
                resp = None
                got_frame = False

                try:
                    req = urllib.request.Request(f"http://{ESP32_IP}:{ESP32_PORT}/stream", headers={"User-Agent": "Mozilla/5.0"})
                    resp = urllib.request.urlopen(req, timeout=2.0)
                    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
                    if sock is not None:
                        sock.settimeout(2.0)
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                    with self.lock:
                        if self.source_gen != gen:
                            resp.close()
                            continue
                        self._active_sock = sock

                    while self.running and self.source_gen == gen:
                        chunk = resp.read(32768)
                        if not chunk:
                            break
                        buf.extend(chunk)

                        end = buf.rfind(b"\xff\xd9")
                        if end != -1:
                            start = buf.rfind(b"\xff\xd8", 0, end)
                            if start != -1:
                                jpg_bytes = bytes(buf[start : end + 2])
                                del buf[: end + 2]
                                img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
                                if img is not None:
                                    if not got_frame:
                                        log_event(f"Streaming live from {ESP32_IP}")
                                    got_frame = True
                                    failed_attempts = 0
                                    img = self._rotate(img)
                                    now = time.perf_counter()
                                    inst = 1.0 / max(1e-5, now - last_arrival)
                                    last_arrival = now
                                    with self.lock:
                                        if self.source_gen == gen:
                                            self.frame = img
                                            self.frame_id += 1
                                            self.last_arrival_ts = now
                                            self.cam_fps = inst if self.cam_fps == 0.0 else (0.85 * self.cam_fps + 0.15 * inst)
                            else:
                                del buf[: end + 2]

                        if len(buf) > 400_000:
                            del buf[: len(buf) - 200_000]
                except Exception:
                    if not got_frame:
                        failed_attempts += 1
                    time.sleep(0.15)
                finally:
                    self._kill_socket()
                    if resp is not None:
                        try:
                            resp.close()
                        except Exception:
                            pass
            else:
                cap = cv2.VideoCapture(WEBCAM_INDEX)
                if not cap.isOpened():
                    time.sleep(0.2)
                    continue
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                log_event("Switched to local laptop webcam")
                last_arrival = time.perf_counter()
                while self.running and self.source_gen == gen:
                    ok, img = cap.read()
                    if not ok or img is None:
                        time.sleep(0.01)
                        continue
                    img = self._rotate(img)
                    now = time.perf_counter()
                    inst = 1.0 / max(1e-5, now - last_arrival)
                    last_arrival = now
                    with self.lock:
                        if self.source_gen == gen:
                            self.frame = img
                            self.frame_id += 1
                            self.last_arrival_ts = now
                            self.cam_fps = inst if self.cam_fps == 0.0 else (0.85 * self.cam_fps + 0.15 * inst)
                cap.release()

    def stop(self):
        self.running = False
        self._kill_socket()
        self.thread.join(timeout=1.0)


class YOLOWorker:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.pending = None
        self.boxes = []
        self.status_str = "Scanning..."
        self.enabled = True
        self.running = True
        self.last_run = 0.0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def ready(self):
        return self.enabled and (time.perf_counter() - self.last_run) >= (1.0 / max(1, state["yolo_max_fps"]))

    def submit(self, small_frame, sx, sy):
        if self.enabled:
            with self.lock:
                self.pending = (small_frame, sx, sy)
            self.event.set()

    def toggle(self):
        with self.lock:
            self.enabled = not self.enabled
            if not self.enabled:
                self.boxes = []
                self.status_str = "Paused [O]"
            else:
                self.status_str = "Scanning..."
            return self.enabled

    def get_results(self):
        with self.lock:
            return self.boxes, self.status_str

    def _worker(self):
        while self.running:
            if not self.event.wait(timeout=0.1):
                continue
            self.event.clear()

            with self.lock:
                if not self.enabled or self.pending is None:
                    continue
                small_frame, sx, sy = self.pending
                self.pending = None

            self.last_run = time.perf_counter()
            try:
                results = self.model(small_frame, imgsz=YOLO_IMG_SIZE, conf=0.45, device=DEVICE, verbose=False)[0]
            except Exception:
                continue

            boxes, labels = [], []
            for box in results.boxes:
                label = self.model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                labels.append(label)
                boxes.append((int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy), label, conf))

            if labels:
                counts = Counter(labels)
                summary = ", ".join(f"{k} x{v}" if v > 1 else k for k, v in counts.most_common(3))
                summary = summary[:22] + "..." if len(summary) > 25 else summary
            else:
                summary = "None detected"

            with self.lock:
                if self.enabled:
                    self.boxes = boxes
                    self.status_str = summary

    def stop(self):
        self.running = False
        self.event.set()
        self.thread.join(timeout=1.0)


# ==============================================================================
# 4. DRAWING & COLOR SAMPLING HELPERS
# ==============================================================================
def draw_corner_box(img, x1, y1, x2, y2, color, corner_len=15):
    cv2.rectangle(img, (x1, y1), (x2, y2), tuple(int(c * 0.4) for c in color), 1)
    cl = min(corner_len, max(4, (x2 - x1) // 4), max(4, (y2 - y1) // 4))
    for px, py, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * cl, py), color, 2)
        cv2.line(img, (px, py), (px, py + dy * cl), color, 2)


def draw_label_pill(img, text, x, y, accent_bgr, scale=0.45):
    h_img, w_img = img.shape[:2]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    bw, bh = tw + 14, th + 10
    x1 = max(4, min(w_img - bw - 4, int(x)))
    y1 = max(4, min(h_img - bh - 4, int(y - bh)))
    cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), (16, 19, 25), -1)
    cv2.rectangle(img, (x1, y1), (x1 + bw, y1 + bh), (55, 65, 82), 1)
    cv2.rectangle(img, (x1, y1), (x1 + 4, y1 + bh), accent_bgr, -1)
    cv2.putText(img, text, (x1 + 10, y1 + bh - 6), cv2.FONT_HERSHEY_SIMPLEX, scale, (248, 250, 255), 1, cv2.LINE_AA)


def classify_hsv_color(h, s, v, is_hair=False):
    if v < 55:
        return "Black"
    if s < 40:
        return "White" if v > 195 else "Gray"
    if is_hair:
        if h < 18 and v < 125:
            return "Dark Brown"
        if 10 <= h <= 28 and v >= 125:
            return "Blonde / Light"
        if h < 12 or h >= 170:
            return "Auburn / Red"
        return "Dark / Black"
    if h < 8 or h >= 172:
        return "Red"
    if h < 20:
        return "Brown" if v < 140 else "Orange"
    if h < 34:
        return "Yellow"
    if h < 82:
        return "Green"
    if h < 102:
        return "Light Blue"
    if h < 132:
        return "Blue"
    if h < 158:
        return "Purple"
    return "Pink"


def sample_region_color(frame, x1, y1, x2, y2, is_hair=False):
    h_img, w_img = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w_img - 1, int(x2)), min(h_img - 1, int(y2))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return "Out of Frame", (70, 75, 85)

    roi_bgr = frame[y1:y2:4, x1:x2:4]
    if roi_bgr.size == 0:
        return "Out of Frame", (70, 75, 85)

    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    flat_bgr = roi_bgr.reshape(-1, 3)

    if is_hair:
        mask = ~((roi_hsv[:, 0] <= 20) & (roi_hsv[:, 1] >= 35) & (roi_hsv[:, 1] <= 155) & (roi_hsv[:, 2] >= 125))
    else:
        mask = roi_hsv[:, 2] < 245
    valid = flat_bgr[mask] if np.count_nonzero(mask) > 8 else flat_bgr

    med_bgr_arr = np.median(valid, axis=0).astype(np.uint8)
    med_hsv = cv2.cvtColor(med_bgr_arr.reshape(1, 1, 3), cv2.COLOR_BGR2HSV)[0, 0]
    return classify_hsv_color(float(med_hsv[0]), float(med_hsv[1]), float(med_hsv[2]), is_hair), tuple(int(c) for c in med_bgr_arr)


# ==============================================================================
# 5. PRE-RENDERED TELEMETRY & DIAGNOSTIC DASHBOARD (1360 x 720)
# ==============================================================================
FEED_W, FEED_H = 880, 720
PANEL_W = 480
CANVAS = np.zeros((FEED_H, FEED_W + PANEL_W, 3), dtype=np.uint8)
STATIC_BUTTONS = []


def _register_static_btn(panel, px1, py1, px2, py2, action_id, text=""):
    cv2.rectangle(panel, (px1, py1), (px2, py2), (42, 50, 66), -1)
    cv2.rectangle(panel, (px1, py1), (px2, py2), (82, 98, 122), 1)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
        cv2.putText(panel, text, (px1 + (px2 - px1 - tw) // 2, py1 + (py2 - py1 + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 248, 255), 1, cv2.LINE_AA)
    STATIC_BUTTONS.append((FEED_W + px1, py1, FEED_W + px2, py2, action_id))


def _build_base_panel():
    panel = np.full((FEED_H, PANEL_W, 3), (18, 21, 27), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, FEED_H), (65, 76, 94), 2)

    # 1. Header Banner (y: 0..50)
    cv2.rectangle(panel, (0, 0), (PANEL_W, 50), (28, 34, 46), -1)
    cv2.line(panel, (0, 50), (PANEL_W, 50), (0, 200, 235), 2)
    cv2.putText(panel, "PROJECT WATCHGUARD", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 228, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "GROUND STATION", (312, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 190, 210), 1, cv2.LINE_AA)

    # 2. 4-Column Telemetry Strip (y: 58..106)
    for idx, title in enumerate(["SOURCE", "CAM FPS", "UI FPS", "DELAY"]):
        x1 = 12 + idx * 115
        cv2.rectangle(panel, (x1, 58), (x1 + 109, 106), (28, 33, 43), -1)
        cv2.rectangle(panel, (x1, 58), (x1 + 109, 106), (58, 70, 88), 1)
        cv2.putText(panel, title, (x1 + 8, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (145, 160, 180), 1, cv2.LINE_AA)

    # 3. 4 AI Pipeline Status Pills (y: 113..139)
    for idx in range(4):
        x1 = 12 + idx * 115
        cv2.rectangle(panel, (x1, 113), (x1 + 109, 139), (25, 29, 38), -1)
        cv2.rectangle(panel, (x1, 113), (x1 + 109, 139), (52, 62, 78), 1)

    # 4. Subject & Scene Analysis Card (y: 146..378)
    cv2.rectangle(panel, (12, 146), (468, 378), (28, 33, 43), -1)
    cv2.rectangle(panel, (12, 146), (468, 378), (62, 75, 94), 1)
    cv2.rectangle(panel, (22, 156), (106, 240), (62, 75, 94), 1)

    attr_labels = [
        ("Age Group", COL_FACE),
        ("Gender", COL_FACE),
        ("Hair Color", COL_HAIR),
        ("Clothing", COL_CLOTH),
        ("Objects", COL_OBJECT),
    ]
    y = 248
    for idx, (label, accent) in enumerate(attr_labels):
        bg = (35, 41, 53) if idx % 2 == 0 else (28, 33, 43)
        cv2.rectangle(panel, (20, y), (460, y + 23), bg, -1)
        cv2.rectangle(panel, (20, y), (24, y + 23), accent, -1)
        cv2.putText(panel, label, (34, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 198, 215), 1, cv2.LINE_AA)
        y += 25

    # 5. Live System Activity Log Card (y: 385..467)
    cv2.rectangle(panel, (12, 385), (468, 467), (22, 26, 34), -1)
    cv2.rectangle(panel, (12, 385), (468, 467), (58, 70, 88), 1)
    cv2.putText(panel, "LIVE SYSTEM ACTIVITY", (22, 402), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 228, 255), 1, cv2.LINE_AA)
    cv2.line(panel, (20, 408), (460, 408), (45, 54, 68), 1)

    # 6. Performance Tuning Controls Card (y: 474..632)
    cv2.rectangle(panel, (12, 474), (468, 632), (28, 33, 43), -1)
    cv2.rectangle(panel, (12, 474), (468, 632), (62, 75, 94), 1)
    cv2.putText(panel, "PERFORMANCE TUNING (CLICK -/+ OR KEYS)", (22, 492), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 228, 255), 1, cv2.LINE_AA)

    slider_meta = [
        ("Wi-Fi Compress [ / ]", "qual_dec", "qual_inc"),
        ("Resolution     , / .", "res_dec", "res_inc"),
        ("AI Frame Skip  - / =", "skip_dec", "skip_inc"),
        ("YOLO Max FPS   ; / '", "yolo_dec", "yolo_inc"),
    ]
    sy = 502
    for label, act_dec, act_inc in slider_meta:
        cv2.putText(panel, label, (22, sy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 206, 222), 1, cv2.LINE_AA)
        _register_static_btn(panel, 382, sy + 1, 417, sy + 25, act_dec, "-")
        _register_static_btn(panel, 423, sy + 1, 458, sy + 25, act_inc, "+")
        sy += 31

    # 7. Action Buttons (Row 1: 3 buttons | Row 2: 4 buttons including [E] EDIT IP)
    _register_static_btn(panel, 12, 640, 158, 673, "toggle_yolo")
    _register_static_btn(panel, 166, 640, 312, 673, "toggle_cam")
    _register_static_btn(panel, 320, 640, 466, 673, "rotate")

    _register_static_btn(panel, 12, 679, 121, 712, "snap", "[S] SNAP")
    _register_static_btn(panel, 127, 679, 236, 712, "scan_ip", "[I] SCAN IP")
    _register_static_btn(panel, 242, 679, 351, 712, "edit_ip")
    _register_static_btn(panel, 357, 679, 466, 712, "toggle_hud")

    return panel


BASE_PANEL = _build_base_panel()


def _draw_dynamic_btn_label(panel, px1, py1, px2, py2, text, bg=None):
    if bg is not None:
        cv2.rectangle(panel, (px1 + 1, py1 + 1), (px2 - 1, py2 - 1), bg, -1)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
    cv2.putText(panel, text, (px1 + (px2 - px1 - tw) // 2, py1 + (py2 - py1 + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 248, 255), 1, cv2.LINE_AA)


def _draw_ip_line(panel, is_detected):
    """Draws either the live editable IP text box or the active target IP label."""
    if editing_ip:
        cursor = "_" if int(time.perf_counter() * 2.5) % 2 == 0 else ""
        cv2.rectangle(panel, (118, 184), (456, 207), (14, 24, 36), -1)
        cv2.rectangle(panel, (118, 184), (456, 207), (0, 228, 255), 1)
        cv2.putText(panel, f"IP: {ip_input_buf}{cursor}  [ENTER]", (124, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, (0, 228, 255), 1, cv2.LINE_AA)
    else:
        sub_txt = (
            "Scanning network IP..." if ip_scan_busy
            else (f"Target: {ESP32_IP}:{ESP32_PORT}  ([E] Edit)" if state["use_esp32"] else "Source: Local Webcam")
        )
        col = (180, 192, 210) if is_detected else (145, 158, 178)
        cv2.putText(panel, sub_txt, (118, 199), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)


def draw_dashboard(video_frame, profile, cam_fps, ui_fps, lag_ms, yolo_on, snap_elapsed, last_snap_name):
    vh, vw = video_frame.shape[:2]
    scale = min(FEED_W / vw, FEED_H / vh)
    nw, nh = int(vw * scale), int(vh * scale)
    xo, yo = (FEED_W - nw) // 2, (FEED_H - nh) // 2

    if yo > 0:
        CANVAS[:yo, :FEED_W] = (14, 16, 20)
        CANVAS[yo + nh :, :FEED_W] = (14, 16, 20)
    if xo > 0:
        CANVAS[yo : yo + nh, :xo] = (14, 16, 20)
        CANVAS[yo : yo + nh, xo + nw : FEED_W] = (14, 16, 20)

    CANVAS[yo : yo + nh, xo : xo + nw] = cv2.resize(video_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if state["hud_on"]:
        cx, cy = FEED_W // 2, FEED_H // 2
        cv2.line(CANVAS, (cx - 14, cy), (cx + 14, cy), (70, 90, 110), 1)
        cv2.line(CANVAS, (cx, cy - 14), (cx, cy + 14), (70, 90, 110), 1)

    rot_label = ROTATION_OPTIONS[state["rot_idx"]][0]
    cam_tag = "ESP32-S3" if state["use_esp32"] else "WEBCAM"
    draw_label_pill(CANVAS[:, :FEED_W], f"{cam_tag} ({ESP32_IP})  |  {vw}x{vh}  |  ROT: {rot_label}", 14, 40, (0, 228, 255))

    if cam_fps == 0.0:
        diag_txt, diag_col = "STREAM: WAITING...", COL_WARN
    elif cam_fps < 11.0 and state["use_esp32"]:
        diag_txt, diag_col = "SLOW WI-FI: PRESS ]", COL_WARN
    elif ui_fps < 13.0:
        diag_txt, diag_col = "HIGH CPU: PRESS =", COL_WARN
    else:
        diag_txt, diag_col = "SYSTEM: SMOOTH", COL_FACE
    draw_label_pill(CANVAS[:, :FEED_W], diag_txt, FEED_W - 205, 40, diag_col)

    if snap_elapsed is not None and snap_elapsed < 2.5:
        cv2.rectangle(CANVAS, (24, FEED_H - 56), (FEED_W - 24, FEED_H - 16), (22, 155, 80), -1)
        cv2.putText(CANVAS, f"SNAPSHOT SAVED: {last_snap_name}", (42, FEED_H - 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    panel = BASE_PANEL.copy()

    # Live Blinking Indicator Dot
    dot_col = COL_FACE if (cam_fps > 0 and int(time.perf_counter() * 2) % 2 == 0) else (65, 85, 80)
    cv2.circle(panel, (454, 26), 5, dot_col, -1)

    # 4-Column Telemetry Values
    cam_col = COL_FACE if cam_fps >= 14 else (COL_HAIR if cam_fps >= 9 else COL_WARN)
    ui_col = COL_FACE if ui_fps >= 15 else (COL_HAIR if ui_fps >= 10 else COL_WARN)
    lag_col = COL_FACE if lag_ms < 90 else (COL_HAIR if lag_ms < 180 else COL_WARN)

    cv2.putText(panel, cam_tag, (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 245, 175), 2, cv2.LINE_AA)
    cv2.putText(panel, f"{cam_fps:.1f} FPS", (135, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.44, cam_col, 2, cv2.LINE_AA)
    cv2.putText(panel, f"{ui_fps:.1f} FPS", (250, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ui_col, 2, cv2.LINE_AA)
    cv2.putText(panel, f"{int(lag_ms)} ms", (365, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.44, lag_col, 2, cv2.LINE_AA)

    # 4 AI Pipeline Status Pills
    pills = [
        ("STREAM: OK" if cam_fps > 0 else "STREAM: --", COL_FACE if cam_fps > 0 else COL_WARN),
        ("FACE: LOCK" if profile["detected"] else "FACE: SCAN", COL_FACE if profile["detected"] else (155, 170, 190)),
        ("ATTR: BUSY" if attr_busy else "ATTR: RDY", COL_HAIR if attr_busy else (155, 170, 190)),
        ("YOLO: ON" if yolo_on else "YOLO: OFF", COL_OBJECT if yolo_on else (130, 140, 155)),
    ]
    for idx, (ptxt, pcol) in enumerate(pills):
        px = 12 + idx * 115
        cv2.circle(panel, (px + 11, 126), 4, pcol, -1)
        cv2.putText(panel, ptxt, (px + 20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.36, pcol, 1, cv2.LINE_AA)

    # Subject Thumbnail, IP Box & Confidence Bar
    if profile["face_thumb"] is not None and profile["face_thumb"].size > 0:
        panel[158:238, 24:104] = cv2.resize(profile["face_thumb"], (80, 80))
        draw_corner_box(panel, 22, 156, 106, 240, COL_FACE, corner_len=10)
        cv2.putText(panel, "SUBJECT LOCKED", (118, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COL_FACE, 2, cv2.LINE_AA)
        _draw_ip_line(panel, True)

        conf = profile["conf"]
        cv2.rectangle(panel, (118, 212), (456, 226), (42, 49, 62), -1)
        fill_w = int(338 * min(1.0, max(0.0, conf / 100.0)))
        cv2.rectangle(panel, (118, 212), (118 + fill_w, 226), COL_FACE, -1)
        cv2.putText(panel, f"CONFIDENCE: {conf:.0f}%", (124, 223), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (15, 20, 25), 1, cv2.LINE_AA)
    else:
        cv2.putText(panel, "NO FACE", (33, 202), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (125, 135, 150), 1, cv2.LINE_AA)
        cv2.putText(panel, "SCANNING FIELD...", (118, 178), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (155, 165, 182), 2, cv2.LINE_AA)
        _draw_ip_line(panel, False)
        cv2.rectangle(panel, (118, 212), (456, 226), (42, 49, 62), -1)
        cv2.putText(panel, "WAITING FOR SUBJECT", (124, 223), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (130, 142, 160), 1, cv2.LINE_AA)

    # Attribute Values
    attr_vals = [
        (profile["age"], None),
        (profile["gender"], None),
        (profile["hair_color"], profile["hair_bgr"]),
        (profile["cloth_color"], profile["cloth_bgr"]),
        (profile["objects_status"], None),
    ]
    y = 248
    for val, swatch in attr_vals:
        cv2.putText(panel, val, (165, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 2, cv2.LINE_AA)
        if swatch is not None and profile["detected"]:
            cv2.rectangle(panel, (426, y + 3), (454, y + 20), swatch, -1)
            cv2.rectangle(panel, (426, y + 3), (454, y + 20), (235, 240, 250), 1)
        y += 25

    # Live Activity Event Log
    with log_lock:
        logs = list(activity_log)
    ly = 423
    for idx, entry in enumerate(logs):
        col = (230, 240, 250) if idx == len(logs) - 1 else (145, 158, 175)
        cv2.putText(panel, entry[:56], (22, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.37, col, 1, cv2.LINE_AA)
        ly += 17

    # Performance Slider Values
    q = state["jpeg_quality"]
    q_desc = "Sharp" if q <= 18 else ("Balanced" if q <= 30 else "Fast Wi-Fi")
    slider_vals = [
        f"{q} ({q_desc})",
        FRAMESIZE_OPTIONS[state["framesize_idx"]][1],
        f"Every {state['detect_every_n']}f",
        f"{state['yolo_max_fps']} FPS",
    ]
    sy = 502
    for val_txt in slider_vals:
        cv2.putText(panel, val_txt, (215, sy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 2, cv2.LINE_AA)
        sy += 31

    # Bottom Action Buttons
    _draw_dynamic_btn_label(panel, 12, 640, 158, 673, f"[O] YOLO: {'ON' if yolo_on else 'OFF'}",
                            bg=(28, 105, 62) if yolo_on else (75, 42, 48))
    _draw_dynamic_btn_label(panel, 166, 640, 312, 673, f"[C] {cam_tag}")
    _draw_dynamic_btn_label(panel, 320, 640, 466, 673, f"[R] ROT: {rot_label}")
    _draw_dynamic_btn_label(panel, 242, 679, 351, 712, "[E] DONE" if editing_ip else "[E] EDIT IP",
                            bg=(0, 125, 155) if editing_ip else None)
    _draw_dynamic_btn_label(panel, 357, 679, 466, 712, f"[V] HUD: {'ON' if state['hud_on'] else 'OFF'}")

    CANVAS[:, FEED_W:] = panel
    return CANVAS


# ==============================================================================
# 6. MAIN LOOP, MOUSE & KEYBOARD HANDLERS
# ==============================================================================
grabber = ZeroLagStreamReader()
yolo_worker = YOLOWorker(yolo_model)

window_name = "Project Watchguard - Ground Station"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, FEED_W + PANEL_W, FEED_H)

last_processed_frame_id = -1
loop_counter = 0
last_yunet_size = (0, 0)
latest_dashboard = None

cached_face_box = None
cached_hair = ("--", (70, 75, 85))
cached_cloth = ("--", (70, 75, 85))
face_miss_count = 0
frames_since_attr = ATTR_REFRESH_INTERVAL
last_lock_log_ts = 0.0

ui_fps = 0.0
last_ui_time = time.perf_counter()
last_snap_time = None
last_snap_name = ""


def _scan_ip_worker():
    global ESP32_IP, ip_scan_busy
    try:
        log_event(f"Scanning subnet from {ESP32_IP}...")
        found = find_esp32_ip(ESP32_IP)
        if found:
            ESP32_IP = found
            log_event(f"IP Scan: Found ESP32 at {ESP32_IP}")
            if state["use_esp32"]:
                grabber.reset_stream()
        else:
            log_event("IP Scan: No ESP32 found on port 81")
    finally:
        ip_scan_busy = False


def commit_edited_ip():
    global ESP32_IP, editing_ip
    new_ip = ip_input_buf.strip()
    editing_ip = False
    if new_ip:
        ESP32_IP = new_ip
        state["use_esp32"] = True
        log_event(f"Target IP set to {ESP32_IP}")
        grabber.reset_stream()
    else:
        log_event("IP edit cancelled")


def trigger_action(action):
    global cached_face_box, cached_age, cached_gender, cached_hair, cached_cloth
    global last_snap_time, last_snap_name, ip_scan_busy, editing_ip, ip_input_buf

    if action == "edit_ip":
        if editing_ip:
            commit_edited_ip()
        else:
            editing_ip = True
            ip_input_buf = ESP32_IP
            log_event("Type new IP and press ENTER (ESC to cancel)")
    elif action == "qual_dec":
        state["jpeg_quality"] = max(10, state["jpeg_quality"] - 4)
        send_esp32_commands([("quality", state["jpeg_quality"])])
        log_event(f"JPEG compression set to {state['jpeg_quality']}")
    elif action == "qual_inc":
        state["jpeg_quality"] = min(58, state["jpeg_quality"] + 4)
        send_esp32_commands([("quality", state["jpeg_quality"])])
        log_event(f"JPEG compression set to {state['jpeg_quality']}")
    elif action == "res_dec":
        state["framesize_idx"] = max(0, state["framesize_idx"] - 1)
        fs_code, fs_name = FRAMESIZE_OPTIONS[state["framesize_idx"]]
        send_esp32_commands([("framesize", fs_code)])
        log_event(f"Resolution set to {fs_name}")
    elif action == "res_inc":
        state["framesize_idx"] = min(len(FRAMESIZE_OPTIONS) - 1, state["framesize_idx"] + 1)
        fs_code, fs_name = FRAMESIZE_OPTIONS[state["framesize_idx"]]
        send_esp32_commands([("framesize", fs_code)])
        log_event(f"Resolution set to {fs_name}")
    elif action == "skip_dec":
        state["detect_every_n"] = max(1, state["detect_every_n"] - 1)
        log_event(f"AI skip set to every {state['detect_every_n']} frames")
    elif action == "skip_inc":
        state["detect_every_n"] = min(10, state["detect_every_n"] + 1)
        log_event(f"AI skip set to every {state['detect_every_n']} frames")
    elif action == "yolo_dec":
        state["yolo_max_fps"] = max(1, state["yolo_max_fps"] - 1)
        log_event(f"YOLO rate capped at {state['yolo_max_fps']} FPS")
    elif action == "yolo_inc":
        state["yolo_max_fps"] = min(15, state["yolo_max_fps"] + 1)
        log_event(f"YOLO rate capped at {state['yolo_max_fps']} FPS")
    elif action == "toggle_yolo":
        enabled = yolo_worker.toggle()
        log_event(f"YOLO object detection {'enabled' if enabled else 'paused'}")
    elif action == "toggle_cam":
        state["use_esp32"] = not state["use_esp32"]
        cached_face_box = None
        cached_hair = ("--", (70, 75, 85))
        cached_cloth = ("--", (70, 75, 85))
        with attr_lock:
            cached_age, cached_gender = "--", "--"
        grabber.reset_stream()
    elif action == "rotate":
        state["rot_idx"] = (state["rot_idx"] + 1) % len(ROTATION_OPTIONS)
        cached_face_box = None
        log_event(f"Feed rotation set to {ROTATION_OPTIONS[state['rot_idx']][0]}")
    elif action == "toggle_hud":
        state["hud_on"] = not state["hud_on"]
        log_event(f"Video HUD overlays {'shown' if state['hud_on'] else 'hidden'}")
    elif action == "scan_ip" and not ip_scan_busy:
        ip_scan_busy = True
        threading.Thread(target=_scan_ip_worker, daemon=True).start()
    elif action == "snap" and latest_dashboard is not None:
        last_snap_name = f"watchguard_{int(time.time())}.png"
        last_snap_time = time.perf_counter()
        snap_copy = latest_dashboard.copy()
        threading.Thread(target=lambda: cv2.imwrite(last_snap_name, snap_copy), daemon=True).start()
        log_event(f"Saved {last_snap_name}")


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        for x1, y1, x2, y2, action in STATIC_BUTTONS:
            if x1 <= x <= x2 and y1 <= y <= y2:
                trigger_action(action)
                break


cv2.setMouseCallback(window_name, on_mouse)

KEY_MAP = {
    ord("["): "qual_dec",
    ord("]"): "qual_inc",
    ord(","): "res_dec",
    ord("."): "res_inc",
    ord("-"): "skip_dec",
    ord("="): "skip_inc",
    ord(";"): "yolo_dec",
    ord("'"): "yolo_inc",
    ord("o"): "toggle_yolo",
    ord("c"): "toggle_cam",
    ord("r"): "rotate",
    ord("v"): "toggle_hud",
    ord("i"): "scan_ip",
    ord("e"): "edit_ip",
    ord("s"): "snap",
}


def process_key(key):
    """Returns False if user pressed Q to quit, True otherwise."""
    global editing_ip, ip_input_buf
    if key == 255:
        return True

    if editing_ip:
        if key in (10, 13):  # Enter
            commit_edited_ip()
        elif key == 27:  # Escape
            editing_ip = False
            log_event("IP edit cancelled")
        elif key in (8, 127):  # Backspace (Windows & Ubuntu)
            ip_input_buf = ip_input_buf[:-1]
        elif (48 <= key <= 57 or key == 46) and len(ip_input_buf) < 15:
            ip_input_buf += chr(key)
        return True

    if key == ord("q"):
        return False
    if key in KEY_MAP:
        trigger_action(KEY_MAP[key])
    return True


print("[READY] Watchguard Ground Station running. Press [E] to edit IP, [I] to scan IP, [Q] to quit.")

try:
    while True:
        raw_frame, frame_id, cam_fps, arrival_ts = grabber.read()
        if raw_frame is None:
            blank = np.full((FEED_H, FEED_W, 3), (14, 16, 20), dtype=np.uint8)
            target = f"ESP32-S3 ({ESP32_IP})" if state["use_esp32"] else "LAPTOP WEBCAM"
            cv2.putText(blank, f"CONNECTING TO {target}...", (170, 340), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 228, 255), 2, cv2.LINE_AA)
            hint = (
                f"TYPING NEW IP: {ip_input_buf}_   (Press ENTER to connect, ESC to cancel)"
                if editing_ip
                else "Press [E] to type IP  |  [I] Auto-Scan IP  |  [C] Switch Cam  |  [Q] Quit"
            )
            cv2.putText(blank, hint, (150, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 200, 220), 1, cv2.LINE_AA)
            empty_prof = {"detected": False, "conf": 0.0, "age": "--", "gender": "--", "hair_color": "--",
                          "hair_bgr": (70, 75, 85), "cloth_color": "--", "cloth_bgr": (70, 75, 85),
                          "objects_status": "Scanning...", "face_thumb": None}
            cv2.imshow(window_name, draw_dashboard(blank, empty_prof, 0.0, 0.0, 0.0, yolo_worker.enabled, None, ""))
            if not process_key(cv2.waitKey(15) & 0xFF):
                break
            continue

        if frame_id == last_processed_frame_id:
            if not process_key(cv2.waitKey(1) & 0xFF):
                break
            continue

        last_processed_frame_id = frame_id
        loop_counter += 1

        now_ui = time.perf_counter()
        inst_ui = 1.0 / max(1e-5, now_ui - last_ui_time)
        last_ui_time = now_ui
        ui_fps = inst_ui if ui_fps == 0.0 else (0.85 * ui_fps + 0.15 * inst_ui)
        lag_ms = max(1.0, (now_ui - arrival_ts) * 1000.0) if arrival_ts > 0 else 0.0

        h, w = raw_frame.shape[:2]
        run_face = (loop_counter % state["detect_every_n"] == 0)
        run_yolo = yolo_worker.ready()

        if run_face or run_yolo:
            scale_down = min(1.0, INFERENCE_MAX_DIM / max(w, h))
            sw, sh = max(32, int(w * scale_down)), max(32, int(h * scale_down))
            small = cv2.resize(raw_frame, (sw, sh), interpolation=cv2.INTER_LINEAR) if scale_down < 1.0 else raw_frame
            sx, sy = w / sw, h / sh

            if run_yolo:
                yolo_worker.submit(small.copy(), sx, sy)

            if run_face:
                if last_yunet_size != (sw, sh):
                    face_detector.setInputSize((sw, sh))
                    last_yunet_size = (sw, sh)

                _, faces = face_detector.detect(small)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: f[2] * f[3])
                    fx, fy, fw, fh = best[0] * sx, best[1] * sy, best[2] * sx, best[3] * sy
                    conf = float(best[-1]) * 100.0
                    nx1, ny1, nx2, ny2 = int(fx), int(fy), int(fx + fw), int(fy + fh)

                    if cached_face_box is None and (now_ui - last_lock_log_ts) > 4.0:
                        log_event(f"Subject locked ({conf:.0f}% confidence)")
                        last_lock_log_ts = now_ui

                    if cached_face_box is not None:
                        ox1, oy1, ox2, oy2, _ = cached_face_box
                        a = BOX_SMOOTHING
                        nx1 = int(a * ox1 + (1 - a) * nx1)
                        ny1 = int(a * oy1 + (1 - a) * ny1)
                        nx2 = int(a * ox2 + (1 - a) * nx2)
                        ny2 = int(a * oy2 + (1 - a) * ny2)

                    cached_face_box = (nx1, ny1, nx2, ny2, conf)
                    face_miss_count = 0
                else:
                    face_miss_count += 1
                    if face_miss_count > FACE_MISS_TOLERANCE:
                        cached_face_box = None
                        cached_hair = ("--", (70, 75, 85))
                        cached_cloth = ("--", (70, 75, 85))
                        with attr_lock:
                            cached_age, cached_gender = "--", "--"

        display = raw_frame.copy()
        yolo_boxes, objects_status = yolo_worker.get_results()

        face_thumb = None
        face_conf = 0.0
        detected = False

        if cached_face_box is not None:
            x1, y1, x2, y2, face_conf = cached_face_box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            fw, fh = x2 - x1, y2 - y1

            if fw > 10 and fh > 10:
                detected = True
                face_thumb = raw_frame[y1:y2, x1:x2]

                hx1, hx2 = x1 + int(fw * 0.15), x2 - int(fw * 0.15)
                hy1, hy2 = max(0, y1 - int(fh * 0.35)), max(0, y1 + int(fh * 0.05))

                cx1, cx2 = max(0, x1 - int(fw * 0.25)), min(w - 1, x2 + int(fw * 0.25))
                cy1, cy2 = min(h - 1, y2 + int(fh * 0.20)), min(h - 1, y2 + int(fh * 1.15))

                if run_face:
                    cached_hair = sample_region_color(raw_frame, hx1, hy1, hx2, hy2, is_hair=True)
                    cached_cloth = sample_region_color(raw_frame, cx1, cy1, cx2, cy2, is_hair=False)

                frames_since_attr += 1
                if frames_since_attr >= ATTR_REFRESH_INTERVAL and not attr_busy:
                    pad_x, pad_y = int(fw * 0.15), int(fh * 0.15)
                    ax1, ay1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    ax2, ay2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
                    crop = raw_frame[ay1:ay2, ax1:ax2]
                    if crop.size > 0:
                        attr_busy = True
                        frames_since_attr = 0
                        threading.Thread(target=_run_age_gender_async, args=(crop.copy(),), daemon=True).start()

                if state["hud_on"]:
                    draw_corner_box(display, x1, y1, x2, y2, COL_FACE)
                    with attr_lock:
                        g_txt, a_txt = cached_gender, cached_age
                    draw_label_pill(display, f"{g_txt} | {a_txt} ({face_conf:.0f}%)", x1, y1 - 6, COL_FACE)

                    if hy2 - hy1 >= 8 and hx2 - hx1 >= 8:
                        draw_corner_box(display, hx1, hy1, hx2, hy2, COL_HAIR, corner_len=8)
                        draw_label_pill(display, f"Hair: {cached_hair[0]}", hx1, hy1 - 4, COL_HAIR, scale=0.40)

                    if cy2 - cy1 >= 8 and cx2 - cx1 >= 8:
                        draw_corner_box(display, cx1, cy1, cx2, cy2, COL_CLOTH, corner_len=10)
                        draw_label_pill(display, f"Cloth: {cached_cloth[0]}", cx1, cy1 - 4, COL_CLOTH, scale=0.40)

        if state["hud_on"]:
            for ox1, oy1, ox2, oy2, label, oconf in yolo_boxes:
                if label == "person":
                    continue
                draw_corner_box(display, ox1, oy1, ox2, oy2, COL_OBJECT, corner_len=10)
                draw_label_pill(display, f"{label} {oconf * 100:.0f}%", ox1, oy1 - 4, COL_OBJECT, scale=0.40)

        with attr_lock:
            cur_age, cur_gender = cached_age, cached_gender

        profile = {
            "detected": detected,
            "conf": face_conf,
            "age": cur_age,
            "gender": cur_gender,
            "hair_color": cached_hair[0],
            "hair_bgr": cached_hair[1],
            "cloth_color": cached_cloth[0],
            "cloth_bgr": cached_cloth[1],
            "objects_status": objects_status,
            "face_thumb": face_thumb,
        }

        snap_elapsed = (time.perf_counter() - last_snap_time) if last_snap_time is not None else None
        latest_dashboard = draw_dashboard(display, profile, cam_fps, ui_fps, lag_ms, yolo_worker.enabled, snap_elapsed, last_snap_name)
        cv2.imshow(window_name, latest_dashboard)

        if not process_key(cv2.waitKey(1) & 0xFF):
            break

finally:
    grabber.stop()
    yolo_worker.stop()
    cv2.destroyAllWindows()
