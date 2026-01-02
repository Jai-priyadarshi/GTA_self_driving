"""
Screen capture module for GTA San Andreas using mss and OpenCV.
Captures game frames from a specified region of the screen.
"""

import numpy as np
import cv2
import mss
from typing import Tuple, Optional


class ScreenCapture:
    """Captures screen frames from a specified region."""
    
    def __init__(self, monitor_region: Optional[dict] = None):
        """
        Initialize screen capture.
        
        Args:
            monitor_region: Dictionary with 'top', 'left', 'width', 'height' keys.
                          If None, captures full screen.
        """
        self.sct = mss.mss()
        self.monitor_region = monitor_region
        
        if monitor_region is None:
            # Default to full screen
            self.monitor_region = {
                "top": 0,
                "left": 0,
                "width": 1920,
                "height": 1080
            }
    
    def capture_frame(self) -> np.ndarray:
        """
        Capture a single frame from the screen.
        
        Returns:
            RGB image as numpy array (height, width, 3)
        """
        screenshot = self.sct.grab(self.monitor_region)
        # Convert to numpy array and convert BGRA to RGB
        frame = np.array(screenshot)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        return frame
    
    def set_region(self, top: int, left: int, width: int, height: int):
        """
        Set the capture region.
        
        Args:
            top: Top coordinate
            left: Left coordinate
            width: Width of capture region
            height: Height of capture region
        """
        self.monitor_region = {
            "top": top,
            "left": left,
            "width": width,
            "height": height
        }
    
    def get_region(self) -> dict:
        """Get the current capture region."""
        return self.monitor_region.copy()
    
    def close(self):
        """Close the screen capture instance."""
        self.sct.close()

