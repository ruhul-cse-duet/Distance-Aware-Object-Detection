import numpy as np
import logging

logger = logging.getLogger(__name__)

def get_object_depth(depth_map, x1, y1, x2, y2):
    """
    Extract median depth value from bounding box region
    
    Args:
        depth_map: Depth estimation map
        x1, y1, x2, y2: Bounding box coordinates
        
    Returns:
        float: Median depth value or 0 if invalid
    """
    try:
        # Validate inputs
        if depth_map is None or depth_map.size == 0:
            logger.warning("Empty depth map provided")
            return 0.0
            
        height, width = depth_map.shape[:2]
        
        # Clamp coordinates to valid range
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height))
        
        # Extract crop
        crop = depth_map[y1:y2, x1:x2]
        
        if crop.size == 0:
            logger.warning(f"Empty crop for bbox ({x1},{y1},{x2},{y2})")
            return 0.0
            
        # Calculate median (more robust than mean)
        depth_value = float(np.median(crop))
        
        # Validate depth value
        if not np.isfinite(depth_value):
            logger.warning(f"Invalid depth value: {depth_value}")
            return 0.0
            
        return depth_value
        
    except Exception as e:
        logger.error(f"Error calculating object depth: {e}")
        return 0.0

def calculate_distance_3d(depth_val, bbox_width, bbox_height, focal_length):
    """
    Calculate 3D distance using depth and bounding box dimensions
    
    Args:
        depth_val: Depth value from depth map
        bbox_width: Width of bounding box in pixels
        bbox_height: Height of bounding box in pixels
        focal_length: Camera focal length
        
    Returns:
        float: Estimated distance in meters
    """
    try:
        if depth_val <= 0 or bbox_height <= 0:
            return 0.0
            
        # Use bbox dimensions for more accurate distance
        # Assuming average human height ~1.7m
        estimated_real_height = 1.7  # meters
        distance = (focal_length * estimated_real_height) / bbox_height
        
        # Combine with depth information
        final_distance = (distance + depth_val * 10) / 2  # Weighted average
        
        return max(0.0, final_distance)
        
    except Exception as e:
        logger.error(f"Error calculating 3D distance: {e}")
        return 0.0
