# Project Watchguard — ESP32-S3 Drone Camera & AI Ground Station

A wireless video streaming and real-time AI monitoring system built for a drone-mounted ESP32-S3 camera and a laptop ground station.

## Files
* `esp32_cam_gimbal.ino` — ESP32 firmware for Wi-Fi video streaming and 2-axis pan/tilt servo gimbal control (GPIO 12 & 13).
* `esp_cam.py` — Python ground station dashboard with zero-lag stream reading and live AI detection.

## AI & Vision Models Used
* **Face Detection:** YuNet (`face_detection_yunet_2023mar.onnx`)
* **Age & Gender Estimation:** GoogleNet (`age_googlenet.onnx`, `gender_googlenet.onnx`)
* **Object Detection:** YOLOv8 Nano (`yolov8n`)
* **Hair & Clothing Color:** OpenCV HSV color analysis

## How to Run
1. Turn on your laptop's mobile hotspot and connect the ESP32-S3 to the same Wi-Fi.
2. Install the Python libraries:
   ```bash
   pip install opencv-python numpy ultralytics
   ```
3. Run the ground station app (AI models download automatically on first launch):
   ```bash
   python esp_cam.py
   ```

## Controls
* **`E`** — Type/edit ESP32 IP address on screen
* **`I`** — Auto-scan subnet for ESP32 IP
* **`C`** — Switch between ESP32-S3 and laptop webcam
* **`O`** — Toggle YOLOv8 object detection ON/OFF
* **`R`** — Rotate camera feed
* **`S`** — Save dashboard screenshot
* **`V`** — Show/hide HUD overlays
* **`[` / `]`** — Adjust Wi-Fi JPEG compression
* **`,` / `.`** — Change resolution (`QVGA`, `CIF`, `VGA`)
* **`Q`** — Quit
