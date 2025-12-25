# 🎯 Distance-Aware Object Detection System

A real-time Flask-based web application that combines **YOLOv8 object detection** with **Depth Anything V2** depth estimation to provide distance-aware object tracking with visual alerts.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Flask](https://img.shields.io/badge/Flask-3.1+-green)
![YOLO](https://img.shields.io/badge/YOLOv8-Ultralytics-yellow)
![License](https://img.shields.io/badge/License-MIT-red)

## 🌟 Features

- **Real-time Object Detection**: YOLOv8n for fast and accurate detection
- **Depth Estimation**: Depth Anything V2 (ViT-L) for precise distance calculation
- **Distance Alerts**: 
  - 🔴 RED warning for objects < 4 meters
  - 🟢 GREEN for safe distance (≥ 4 meters)
- **Object Tracking**: Maintains unique IDs for tracked objects
- **Live Webcam Stream**: Browser-based real-time video feed
- **Performance Optimized**: Cached depth estimation (updates every 8 frames)
- **GPU Support**: Automatic CUDA detection for faster processing

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Docker Setup](#docker-setup)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [API Endpoints](#api-endpoints)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## 🔧 Prerequisites

- Python 3.12+
- Webcam/Camera device
- CUDA-compatible GPU (optional, for better performance)
- 4GB+ RAM recommended

## 📦 Installation

### 1. Clone the Repository

```bash
git clone (https://github.com/ruhul-cse-duet/Distance-Aware-Object-Detection.git)
cd Distance_aware_detection_flask
```

### 2. Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download YOLO Model (if not included)

```bash
# The YOLOv8n model will be automatically downloaded on first run
# Or manually place yolov8n.pt in the project root
```

### 5. Run the Application

```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## 🐳 Docker Setup

### Build Docker Image

```bash
docker build -t distance-detection-app .
```

### Run Docker Container

#### CPU Version (No GPU)
```bash
docker run -p 5000:5000 --device=/dev/video0:/dev/video0 distance-detection-app
```

#### GPU Version (NVIDIA GPU with CUDA)
```bash
docker run --gpus all -p 5000:5000 --device=/dev/video0:/dev/video0 distance-detection-app
```

#### With Custom Webcam Device
```bash
# Windows (using USB camera)
docker run -p 5000:5000 --device=/dev/video1:/dev/video0 distance-detection-app

# List available cameras first
ls /dev/video*
```

### Docker Compose (Recommended)

```bash
docker-compose up -d
```

Stop containers:
```bash
docker-compose down
```

## 📁 Project Structure

```
Distance_aware_detection_flask/
│
├── app.py                      # Main Flask application
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker build instructions
├── docker-compose.yml          # Docker Compose configuration
├── .dockerignore              # Docker ignore patterns
├── README.md                   # Project documentation
│
├── models/                     # Detection and tracking models
│   ├── yolo_detector.py       # YOLO detection wrapper
│   ├── depth_model.py         # Depth Anything V2 wrapper
│   └── tracker.py             # Object tracking logic
│
├── utils/                      # Utility functions
│   ├── distance_utils.py      # Distance calculation
│   ├── calibration.py         # Camera calibration
│   └── visualization.py       # Drawing utilities
│
├── templates/                  # HTML templates
│   └── index.html             # Main web interface
│
├── static/                     # Static files
│   └── style.css              # CSS styling
│
└── yolov8n.pt                  # YOLOv8 nano model weights

```

## 🚀 Usage

### Starting the Application

```bash
# Activate virtual environment
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Run the app
python app.py
```

### Accessing the Web Interface

1. Open browser: `http://localhost:5000`
2. Allow camera permissions when prompted
3. View real-time detection with distance information

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Main web interface |
| `/video` | GET | Video stream endpoint (MJPEG) |

## ⚙️ Configuration

Edit `config.py` to customize settings:

```python
# Device Configuration
DEVICE = "cuda"  # or "cpu"

# Model Configuration
YOLO_MODEL = "yolov8n.pt"  # YOLOv8 model path
DEPTH_ENCODER = "vitl"      # Depth model encoder
DEPTH_REPO = "depth-anything/Depth-Anything-V2-Large"

# Camera Calibration
FOCAL_LENGTH = 721.5377  # Adjust for your camera

# Distance Thresholds
DANGER_DISTANCE = 4.0    # meters (red alert)
SAFE_DISTANCE = 4.0      # meters (green)

# Performance Settings
DEPTH_CACHE_FRAMES = 8   # Update depth every N frames
FRAME_WIDTH = 640
FRAME_HEIGHT = 384
```

### Adjusting Distance Threshold

Edit in `app.py`:
```python
if distance < 4:  # Change this value (in meters)
    color = "RED"
else:
    color = "GREEN"
```

## 🔍 How It Works

### Detection Pipeline

1. **Frame Capture**: Webcam captures real-time video (640×384)
2. **Object Detection**: YOLOv8n identifies objects in frame
3. **Depth Estimation**: Depth Anything V2 generates depth map (cached for 8 frames)
4. **Distance Calculation**: Combines depth data + bounding box to estimate distance
5. **Tracking**: Assigns unique IDs to track objects across frames
6. **Visualization**: Draws bounding boxes with distance labels
7. **Alert System**: Color-codes based on distance threshold

### Distance Calculation Formula

```python
distance (meters) = (focal_length × real_height) / pixel_height
```

## 🛠️ Tech Stack

- **Backend**: Flask 3.1+
- **Computer Vision**: OpenCV, Ultralytics YOLOv8
- **Deep Learning**: PyTorch 2.7+, Depth-Anything-V2
- **Deployment**: Docker, Docker Compose
- **Frontend**: HTML5, CSS3, MJPEG streaming

## ⚠️ Troubleshooting

### Camera Not Found

```bash
# Check available cameras (Linux)
ls /dev/video*

# Test camera access
python -c "import cv2; print(cv2.VideoCapture(0).isOpened())"
```

**Fix**: Change camera index in `app.py`:
```python
cap = cv2.VideoCapture(1)  # Try different index (0, 1, 2...)
```

### CUDA Out of Memory

**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce frame size in `app.py`:
   ```python
   frame = cv2.resize(frame, (480, 320))  # Smaller resolution
   ```

2. Use CPU instead:
   ```python
   # config.py
   DEVICE = "cpu"
   ```

3. Increase depth cache frames:
   ```python
   if frame_count % 15 == 0:  # Update less frequently
   ```

### Slow Performance


**Optimizations**:
- ✅ Already using cached depth (every 8 frames)
- Use smaller YOLO model: `yolov8n.pt` (nano)
- Reduce frame resolution
- Enable GPU/CUDA if available

### Module Import Errors

```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Check PyTorch installation
python -c "import torch; print(torch.__version__)"
```

### Port Already in Use

```bash
# Change port in app.py
app.run(debug=False, host="0.0.0.0", port=5001)  # Use different port
```

## 📊 Performance Metrics

| Configuration | FPS | Latency | GPU Usage |
|--------------|-----|---------|-----------|
| RTX 3060 + 640×384 | ~25 | ~40ms | ~60% |
| CPU Only + 640×384 | ~8 | ~125ms | N/A |
| RTX 3060 + 480×320 | ~35 | ~28ms | ~45% |

## 🎯 Future Enhancements

- [ ] Multi-camera support
- [ ] Distance history graphs
- [ ] Email/SMS alerts for danger zone
- [ ] Recording functionality
- [ ] RESTful API for predictions
- [ ] Mobile app integration
- [ ] Custom object training
- [ ] Garbage classification integration


## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) - Object detection
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) - Depth estimation
- [Flask](https://flask.palletsprojects.com/) - Web framework
- [OpenCV](https://opencv.org/) - Computer vision library

## 📧 Contact
[Md Ruhul Amin](https://www.linkedin.com/in/ruhul-duet-cse/);  
Email: ruhul.cse.duet@gmail.com

For questions or support, please open an issue on GitHub.

## 🔗 Related Projects

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Depth Anything V2 Paper](https://arxiv.org/abs/2406.09414)
- [Flask Documentation](https://flask.palletsprojects.com/)

---

**Made with ❤️ for Computer Vision**
