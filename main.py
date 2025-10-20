import cv2
import numpy as np
from utils import predict_yolo, map_depth
import torch

# Load MiDaS
device = "cuda" if torch.cuda.is_available() else "cpu"
midas, transforms = torch.hub.load("intel-isl/MiDaS", "MiDaS_small"), torch.hub.load("intel-isl/MiDaS", "transforms")
midas.to(device).eval()
transform = transforms.small_transform

def prepare_input(frame):
    """Prepare frame for MiDaS."""
    from PIL import Image
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    t = transform(img_rgb)
    if hasattr(t, "dim"):
        tensor = t
    else:
        import torch
        tensor = torch.as_tensor(t)
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    return tensor.to(device)

def get_depth(frame):
    """Return depth map from MiDaS."""
    import torch.nn.functional as F
    tensor = prepare_input(frame)
    with torch.no_grad():
        pred = midas(tensor)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        if pred.dim() == 4 and pred.shape[1] == 1:
            pred = pred.squeeze(1)
        if pred.dim() == 3:
            pred = pred.squeeze(0)
        H, W = frame.shape[:2]
        up = F.interpolate(pred.unsqueeze(0).unsqueeze(0), size=(H,W), mode="bicubic", align_corners=False)
        depth = up.squeeze().cpu().numpy()
        return depth

# Webcam loop
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO predictions
    objects = predict_yolo(frame)

    # MiDaS depth
    depth_map = get_depth(frame)

    # Draw boxes with distance
    for obj in objects:
        x1, y1, x2, y2 = obj["xyxy"]
        region = depth_map[y1:y2, x1:x2]
        med_depth = float(np.median(region))
        real_dist = map_depth(med_depth)
        label = f'{obj["class"]} {real_dist:.2f} m'
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(frame, label, (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    cv2.imshow("YOLO + MiDaS Distance", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
