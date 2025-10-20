import cv2
import numpy as np
import json
from ultralytics import YOLO

# Load YOLO model once
yolo_model = YOLO("models/best.pt")

# Load MiDaS calibration
with open("midas_calib.json") as f:
    calib = json.load(f)

quad_coefs = calib["quad"]["coefs"]

def map_depth(pred):
    """Convert MiDaS predicted depth to meters using quadratic fit."""
    return float(np.polyval(quad_coefs, pred))

def predict_yolo(img):
    """Run YOLO detection and return boxes and classes."""
    results = yolo_model(img, conf=0.25)
    res = results[0]
    output = []
    for box in res.boxes:
        xyxy = [int(v) for v in box.xyxy[0].tolist()]
        cls = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        output.append({"class": yolo_model.names[cls], "conf": conf, "xyxy": xyxy})
    return output
