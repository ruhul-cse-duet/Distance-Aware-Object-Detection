# 🚀 Quick Start Guide

## Installation (5 minutes)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open Browser
```
http://localhost:5000
```

That's it! 🎉

---

## Docker Quick Start (2 minutes)

### Build and Run
```bash
docker-compose up -d
```

### Stop
```bash
docker-compose down
```

---

## Common Issues & Solutions

### Camera Not Found
```python
# In app.py, change camera index:
import cv2
cap = cv2.VideoCapture(1)  # Try 1, 2, etc.
```

### Out of Memory
```python
# In app.py, reduce resolution:
frame = cv2.resize(frame, (480, 320))
```

### Slow Performance
```python
# In app.py, update depth less frequently:
if frame_count % 15 == 0:  # Instead of 8
```

---

## Project Features

✅ **Real-time Detection** - YOLOv8n for fast object detection
✅ **Distance Estimation** - Depth-Anything-V2 for accurate depth
✅ **Visual Alerts** - Color-coded warnings (RED < 4m, GREEN ≥ 4m)
✅ **Object Tracking** - Unique IDs for tracked objects
✅ **Error Handling** - Comprehensive logging and recovery
✅ **Docker Support** - Easy deployment with containers
✅ **Health Monitoring** - `/health` endpoint for status checks

---

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `/` | Main web interface |
| `/video` | MJPEG video stream |
| `/health` | Health check (JSON) |

---

## Configuration

Edit `config.py`:

```python
DEVICE = "cuda"  # or "cpu"
YOLO_MODEL = "yolov8n.pt"
FOCAL_LENGTH = 721.5377  # Adjust for your camera
```

---

## Logs

All logs saved to `app.log`:
```bash
tail -f app.log  # Monitor logs in real-time
```

---

## Need Help?

Check `README.md` for detailed documentation!
