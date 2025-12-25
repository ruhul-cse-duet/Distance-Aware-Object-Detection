import logging
import numpy as np

logger = logging.getLogger(__name__)

def depth_to_meters(depth_value, bbox_height_px, real_height=1.5, focal=721.5):
    """
    Convert depth value and bounding box height to distance in meters
    
    Args:
        depth_value: Depth value from depth map (0-1 normalized)
        bbox_height_px: Height of bounding box in pixels
        real_height: Estimated real-world height of object (meters)
        focal: Camera focal length in pixels
        
    Returns:
        float: Estimated distance in meters
    """
    try:
        # Validate inputs
        if bbox_height_px <= 0:
            logger.warning(f"Invalid bbox height: {bbox_height_px}")
            return 0.0
            
        if focal <= 0:
            logger.warning(f"Invalid focal length: {focal}")
            return 0.0
        
        # Calculate distance using pinhole camera model
        distance = (real_height * focal) / bbox_height_px
        
        # Validate result
        if not np.isfinite(distance) or distance < 0:
            return 0.0
            
        # Clamp to reasonable range (0-100 meters)
        distance = min(100.0, max(0.0, distance))
        
        return round(distance, 2)
        
    except Exception as e:
        logger.error(f"Error converting depth to meters: {e}")
        return 0.0

def calibrate_camera(reference_distance, reference_height_px, real_height=1.5):
    """
    Calculate focal length from reference measurement
    
    Args:
        reference_distance: Known distance to object (meters)
        reference_height_px: Object height in pixels at reference distance
        real_height: Real-world height of object (meters)
        
    Returns:
        float: Calculated focal length
        
    Example:
        # Stand 2 meters from camera, measure person's height in pixels
        focal = calibrate_camera(2.0, 350, 1.7)  # 350px at 2m for 1.7m person
    """
    try:
        if reference_distance <= 0 or reference_height_px <= 0 or real_height <= 0:
            logger.error("Invalid calibration parameters")
            return 721.5  # Return default
            
        focal_length = (reference_height_px * reference_distance) / real_height
        
        logger.info(f"Calibrated focal length: {focal_length:.2f}")
        return focal_length
        
    except Exception as e:
        logger.error(f"Error calibrating camera: {e}")
        return 721.5  # Return default KITTI focal length

def get_object_real_size(class_name):
    """
    Get estimated real-world size for different object classes
    
    Args:
        class_name: Object class name from YOLO
        
    Returns:
        tuple: (height, width) in meters
    """
    # Average sizes for common objects (height, width)
    sizes = {
        "person": (1.7, 0.5),
        "car": (1.5, 1.8),
        "truck": (2.5, 2.5),
        "bus": (3.0, 2.5),
        "motorcycle": (1.2, 0.8),
        "bicycle": (1.5, 0.6),
        "dog": (0.6, 0.4),
        "cat": (0.3, 0.3),
        "chair": (0.9, 0.5),
        "bottle": (0.25, 0.08),
        "laptop": (0.02, 0.35),
    }
    
    return sizes.get(class_name.lower(), (1.5, 0.5))  # Default: person-sized
