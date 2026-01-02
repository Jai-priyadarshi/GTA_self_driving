"""
Keyboard control module for GTA San Andreas using pydirectinput.
Handles sending keyboard inputs to the game.
"""

import pydirectinput
import time
from typing import Optional


class KeyboardController:
    """Controls keyboard inputs for GTA San Andreas."""
    
    # Action mappings
    ACTION_STRAIGHT = 0  # W
    ACTION_LEFT = 1      # W + A
    ACTION_RIGHT = 2     # W + D
    
    def __init__(self, key_delay: float = 0.05):
        """
        Initialize keyboard controller.
        
        Args:
            key_delay: Delay between key presses (seconds)
        """
        self.key_delay = key_delay
        pydirectinput.FAILSAFE = False  # Disable failsafe for game control
    
    def press_action(self, action: int, duration: float = 0.1):
        """
        Press a key action.
        
        Args:
            action: Action ID (0=straight, 1=left, 2=right)
            duration: How long to hold the key (seconds)
        """
        if action == self.ACTION_STRAIGHT:
            pydirectinput.keyDown('w')
            time.sleep(duration)
            pydirectinput.keyUp('w')
        elif action == self.ACTION_LEFT:
            pydirectinput.keyDown('w')
            pydirectinput.keyDown('a')
            time.sleep(duration)
            pydirectinput.keyUp('w')
            pydirectinput.keyUp('a')
        elif action == self.ACTION_RIGHT:
            pydirectinput.keyDown('w')
            pydirectinput.keyDown('d')
            time.sleep(duration)
            pydirectinput.keyUp('w')
            pydirectinput.keyUp('d')
        else:
            raise ValueError(f"Invalid action: {action}")
    
    def reset_episode(self, teleport_delay: float = 0.5, wait_after_teleport: float = 1.0):
        """
        Reset episode by teleporting to waypoint.
        Sequence: Y (enter teleport mode) -> delay -> X (teleport) -> wait
        
        Args:
            teleport_delay: Delay between Y and X presses (seconds)
            wait_after_teleport: Wait time after teleport (seconds)
        """
        # Press Y to enter teleport mode
        pydirectinput.press('y')
        time.sleep(teleport_delay)
        
        # Press X to teleport to waypoint
        pydirectinput.press('x')
        time.sleep(wait_after_teleport)
    
    def release_all_keys(self):
        """Release all movement keys."""
        keys = ['w', 'a', 's', 'd']
        for key in keys:
            try:
                pydirectinput.keyUp(key)
            except:
                pass

