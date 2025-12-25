from flask import Flask, render_template, Response, jsonify
import cv2
import torch
import logging
from datetime import datetime

from config import *
from models.yolo_detector import YOLODetector
from models.depth_model import DepthEstimator
from utils.distance_utils import get_object_depth
from utils.calibration import depth_to_meters
from utils.visualization import draw

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global variables
cap = None
yolo = None
depth_model = None

def initialize_models():
    """Initialize YOLO and Depth models with error handling"""
    global yolo, depth_model
    
    try:
        logger.info("Initializing YOLO detector...")
        yolo = YOLODetector(YOLO_MODEL)
        logger.info(f"✓ YOLO model loaded: {YOLO_MODEL}")
        
        logger.info("Initializing Depth Estimator...")
        depth_model = DepthEstimator(DEVICE)
        logger.info(f"✓ Depth model loaded on device: {DEVICE}")
        
        return True
        
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        return False
    except Exception as e:
        logger.error(f"Failed to initialize models: {e}")
        return False

def initialize_camera(camera_index=0):
    """Initialize camera with error handling"""
    global cap
    
    try:
        logger.info(f"Attempting to open camera {camera_index}...")
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            logger.error(f"Failed to open camera {camera_index}")
            return False
            
        # Test read
        ret, frame = cap.read()
        if not ret:
            logger.error("Camera opened but cannot read frames")
            cap.release()
            return False
            
        logger.info(f"✓ Camera {camera_index} initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Camera initialization error: {e}")
        return False

def gen_frames():
    """Generate video frames with comprehensive error handling"""
    frame_count = 0
    cached_depth = None
    error_count = 0
    max_errors = 10

    while True:
        try:
            # Check if camera is available
            if cap is None or not cap.isOpened():
                logger.error("Camera not available")
                break
                
            success, frame = cap.read()
            if not success:
                error_count += 1
                logger.warning(f"Failed to read frame (attempt {error_count}/{max_errors})")
                
                if error_count >= max_errors:
                    logger.error("Max frame read errors reached. Stopping stream.")
                    break
                continue
            
            # Reset error counter on successful read
            error_count = 0

            # Resize frame
            try:
                frame = cv2.resize(frame, (640, 384))
            except Exception as e:
                logger.error(f"Frame resize error: {e}")
                continue

            frame_count += 1

            # Object detection with error handling
            try:
                results = yolo.detect(frame)
            except Exception as e:
                logger.error(f"YOLO detection error: {e}")
                continue

            # Depth estimation with caching
            try:
                if cached_depth is None or frame_count % 8 == 0:
                    cached_depth = depth_model.infer(frame)
                depth_map = cached_depth
            except Exception as e:
                logger.error(f"Depth estimation error: {e}")
                # Continue without depth if it fails
                depth_map = None

            # Process detections
            try:
                for box in results.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else -1
                    cls = int(box.cls[0])

                    # Calculate distance if depth map available
                    if depth_map is not None:
                        try:
                            depth_val = get_object_depth(depth_map, x1, y1, x2, y2)
                            bbox_h = y2 - y1
                            distance = depth_to_meters(depth_val, bbox_h)
                            
                            # Validate distance
                            if distance < 0 or distance > 100:
                                distance = 0.0  # Invalid distance
                                
                        except Exception as e:
                            logger.warning(f"Distance calculation error: {e}")
                            distance = 0.0
                    else:
                        distance = 0.0

                    # Determine color based on distance
                    if distance == 0.0:
                        color = "GRAY"  # Unknown distance
                    elif distance < 4:
                        color = "RED"
                    else:
                        color = "GREEN"

                    # Create label
                    label = f"ID:{track_id} {results.names[cls]} {distance:.1f}m"
                    
                    # Draw bounding box
                    try:
                        draw(frame, x1, y1, x2, y2, label, color)
                    except Exception as e:
                        logger.warning(f"Drawing error: {e}")
                        
            except Exception as e:
                logger.error(f"Detection processing error: {e}")

            # Encode frame
            try:
                _, buffer = cv2.imencode(".jpg", frame)
                frame_bytes = buffer.tobytes()

                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       frame_bytes + b"\r\n")
                       
            except Exception as e:
                logger.error(f"Frame encoding error: {e}")
                continue
                
        except KeyboardInterrupt:
            logger.info("Stream interrupted by user")
            break
        except Exception as e:
            logger.error(f"Unexpected error in frame generation: {e}")
            break

    # Cleanup
    logger.info("Stopping video stream")

@app.route("/")
def index():
    """Render main page"""
    try:
        return render_template("index.html")
    except Exception as e:
        logger.error(f"Error rendering index: {e}")
        return jsonify({"error": "Failed to load page"}), 500


@app.route("/video")
def video():
    """Video streaming route"""
    try:
        return Response(gen_frames(),
                       mimetype="multipart/x-mixed-replace; boundary=frame")
    except Exception as e:
        logger.error(f"Video streaming error: {e}")
        return jsonify({"error": "Video stream unavailable"}), 500

@app.route("/health")
def health():
    """Health check endpoint"""
    status = {
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "camera": cap is not None and cap.isOpened() if cap else False,
        "models_loaded": yolo is not None and depth_model is not None,
        "device": DEVICE
    }
    return jsonify(status)

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {error}")
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    try:
        logger.info("=" * 60)
        logger.info("Distance-Aware Object Detection System Starting...")
        logger.info("=" * 60)
        
        # Initialize models
        if not initialize_models():
            logger.error("Failed to initialize models. Exiting.")
            exit(1)
        
        # Initialize camera
        if not initialize_camera(0):
            logger.warning("Primary camera (0) not available, trying camera 1...")
            if not initialize_camera(1):
                logger.error("No camera available. Exiting.")
                exit(1)
        
        logger.info("=" * 60)
        logger.info("System initialized successfully!")
        logger.info(f"Server running on http://0.0.0.0:5000")
        logger.info(f"Health check: http://0.0.0.0:5000/health")
        logger.info("=" * 60)
        
        # Start Flask app
        app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
        
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
    finally:
        # Cleanup
        if cap is not None:
            cap.release()
            logger.info("Camera released")
        logger.info("Application stopped")
