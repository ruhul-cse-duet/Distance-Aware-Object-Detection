import cv2
import logging

logger = logging.getLogger(__name__)

# Color mapping (BGR format for OpenCV)
COLORS = {
    "RED": (0, 0, 255),      # Danger
    "GREEN": (0, 255, 0),    # Safe
    "GRAY": (128, 128, 128), # Unknown
    "YELLOW": (0, 255, 255), # Warning
    "BLUE": (255, 0, 0)      # Info
}

def draw(frame, x1, y1, x2, y2, label, color="GREEN"):
    """
    Draw bounding box and label on frame with error handling
    
    Args:
        frame: Image frame
        x1, y1, x2, y2: Bounding box coordinates
        label: Text label to display
        color: Color name (RED, GREEN, GRAY, etc.)
    """
    try:
        # Validate coordinates
        height, width = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        
        # Get color (default to green if invalid)
        box_color = COLORS.get(color, COLORS["GREEN"])
        
        # Draw rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        
        # Calculate text size for background
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
        )
        
        # Draw background rectangle for text
        text_y = max(y1 - 5, text_height + 5)
        cv2.rectangle(
            frame,
            (x1, text_y - text_height - baseline),
            (x1 + text_width, text_y + baseline),
            box_color,
            -1  # Filled rectangle
        )
        
        # Draw text
        cv2.putText(
            frame,
            label,
            (x1, text_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),  # White text
            2,
            cv2.LINE_AA
        )
        
    except Exception as e:
        logger.error(f"Error drawing on frame: {e}")

def draw_info_panel(frame, fps=0, object_count=0):
    """
    Draw information panel on frame
    
    Args:
        frame: Image frame
        fps: Frames per second
        object_count: Number of detected objects
    """
    try:
        height, width = frame.shape[:2]
        panel_height = 60
        
        # Draw semi-transparent panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Draw text info
        info_text = f"FPS: {fps:.1f} | Objects: {object_count}"
        cv2.putText(
            frame,
            info_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )
        
    except Exception as e:
        logger.error(f"Error drawing info panel: {e}")
