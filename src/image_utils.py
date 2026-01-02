"""
Image preprocessing utilities for converting frames to observation format.
Converts RGB frames to 84x84 grayscale images for the RL agent.
"""

import numpy as np
import cv2
from typing import Tuple


def preprocess_frame(frame: np.ndarray, target_size: Tuple[int, int] = (84, 84)) -> np.ndarray:
    """
    Preprocess a frame to observation format.
    
    Args:
        frame: Input RGB frame (height, width, 3)
        target_size: Target size (height, width), default (84, 84)
    
    Returns:
        Grayscale image as numpy array (height, width) normalized to [0, 1]
    """
    # Convert RGB to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    
    # Resize to target size
    resized = cv2.resize(gray, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
    
    # Normalize to [0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized


def stack_frames(frames: list, stack_size: int = 4) -> np.ndarray:
    """
    Stack multiple frames together for temporal information.
    
    Args:
        frames: List of frames (each is height x width)
        stack_size: Number of frames to stack
    
    Returns:
        Stacked frames as numpy array (height, width, stack_size)
    """
    if len(frames) < stack_size:
        # Pad with the last frame if not enough frames
        frames = frames + [frames[-1]] * (stack_size - len(frames))
    
    # Take the last stack_size frames
    frames_to_stack = frames[-stack_size:]
    
    # Stack along the last dimension
    stacked = np.stack(frames_to_stack, axis=-1)
    
    return stacked

