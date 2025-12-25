import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
YOLO_MODEL = "yolov8n.pt"

DEPTH_ENCODER = "vitl"
DEPTH_REPO = "depth-anything/Depth-Anything-V2-Large"
DEPTH_CKPT = "depth_anything_v2_vitl.pth"

FOCAL_LENGTH = 721.5377  # KITTI camera
