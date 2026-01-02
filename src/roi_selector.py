"""
ROI (Region of Interest) selector for screen capture.
Allows interactive selection of screen region using mouse.
"""

import cv2
import numpy as np
import mss
from typing import Tuple, Optional


class ROISelector:
    """Interactive ROI selector using mouse callbacks."""
    
    def __init__(self):
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.current_frame = None
        self.window_name = "Select ROI - Click and drag, then press SPACE to confirm or ESC to cancel"
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for drawing ROI rectangle."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
        
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
    
    def select_roi(self, monitor_region: Optional[dict] = None) -> Optional[dict]:
        """
        Interactively select ROI from screen.
        
        Args:
            monitor_region: Optional region to capture first (for preview).
                          If None, captures full screen.
        
        Returns:
            Dictionary with 'top', 'left', 'width', 'height' keys,
            or None if cancelled.
        """
        # Capture initial screen
        sct = mss.mss()
        
        if monitor_region is None:
            # Get primary monitor dimensions
            monitor = sct.monitors[1]  # Primary monitor
            monitor_region = {
                "top": monitor["top"],
                "left": monitor["left"],
                "width": monitor["width"],
                "height": monitor["height"]
            }
        
        # Capture frame
        screenshot = sct.grab(monitor_region)
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        self.current_frame = frame.copy()
        
        # Clean up any existing windows first
        cv2.destroyAllWindows()
        
        # Create window and set mouse callback
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        
        print("\n" + "="*60)
        print("ROI Selector Instructions:")
        print("1. Click and drag to select the region")
        print("2. Press SPACE to confirm selection")
        print("3. Press ESC to cancel")
        print("4. Press 'r' to reset selection")
        print("="*60 + "\n")
        
        roi_selected = False
        roi_region = None
        
        while True:
            # Create display frame
            display_frame = self.current_frame.copy()
            
            # Draw rectangle if selecting
            if self.start_point and self.end_point:
                cv2.rectangle(
                    display_frame,
                    self.start_point,
                    self.end_point,
                    (0, 255, 0),
                    2
                )
                
                # Calculate and display dimensions
                width = abs(self.end_point[0] - self.start_point[0])
                height = abs(self.end_point[1] - self.start_point[1])
                
                # Display dimensions text
                text = f"{width}x{height}"
                cv2.putText(
                    display_frame,
                    text,
                    (self.start_point[0], self.start_point[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )
            
            cv2.imshow(self.window_name, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE to confirm
                if self.start_point and self.end_point:
                    # Calculate ROI coordinates
                    x1, y1 = self.start_point
                    x2, y2 = self.end_point
                    
                    # Ensure x1 < x2 and y1 < y2
                    left = min(x1, x2)
                    top = min(y1, y2)
                    width = abs(x2 - x1)
                    height = abs(y2 - y1)
                    
                    if width > 10 and height > 10:  # Minimum size check
                        # Convert to absolute screen coordinates
                        roi_region = {
                            "top": monitor_region["top"] + top,
                            "left": monitor_region["left"] + left,
                            "width": width,
                            "height": height
                        }
                        roi_selected = True
                        print(f"\nROI Selected: top={roi_region['top']}, left={roi_region['left']}, "
                              f"width={roi_region['width']}, height={roi_region['height']}")
                        break
                    else:
                        print("Selection too small! Please select a larger region.")
                else:
                    print("Please select a region first!")
            
            elif key == 27:  # ESC to cancel
                print("\nROI selection cancelled.")
                break
            
            elif key == ord('r'):  # Reset selection
                self.start_point = None
                self.end_point = None
                print("Selection reset.")
        
        # Explicitly destroy the window
        try:
            cv2.destroyWindow(self.window_name)
        except:
            pass
        cv2.destroyAllWindows()
        sct.close()
        
        return roi_region if roi_selected else None


def select_screen_roi() -> Optional[dict]:
    """
    Convenience function to select ROI from screen.
    
    Returns:
        Dictionary with ROI coordinates or None if cancelled.
    """
    selector = ROISelector()
    return selector.select_roi()


def load_roi_from_json(json_path: str = "roi_config.json") -> Optional[dict]:
    """
    Load ROI configuration from JSON file.
    
    Args:
        json_path: Path to JSON file containing ROI configuration
        
    Returns:
        Dictionary with ROI coordinates or None if file doesn't exist or is invalid
    """
    import json
    import os
    
    if not os.path.exists(json_path):
        return None
    
    try:
        with open(json_path, 'r') as f:
            roi_config = json.load(f)
        
        # Validate required keys
        required_keys = ['top', 'left', 'width', 'height']
        if all(key in roi_config for key in required_keys):
            return roi_config
        else:
            print(f"Warning: {json_path} is missing required keys: {required_keys}")
            return None
    except json.JSONDecodeError as e:
        print(f"Warning: Failed to parse {json_path}: {e}")
        return None
    except Exception as e:
        print(f"Warning: Error loading {json_path}: {e}")
        return None


def select_roi_from_region(monitor_region: dict) -> Optional[dict]:
    """
    Select ROI from a specific screen region.
    
    Args:
        monitor_region: Region to capture and select from.
    
    Returns:
        Dictionary with ROI coordinates or None if cancelled.
    """
    selector = ROISelector()
    return selector.select_roi(monitor_region)

