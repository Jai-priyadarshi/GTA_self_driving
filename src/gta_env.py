"""
GTA San Andreas environment wrapper compatible with OpenAI Gym.
Implements screen capture, keyboard control, and episode management.
"""

import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    # Fallback to gym if gymnasium not available
    import gym
    from gym import spaces
import time
import cv2
from collections import deque
from typing import Tuple, Optional, Dict, Any

from .screen_capture import ScreenCapture
from .keyboard_control import KeyboardController
from .image_utils import preprocess_frame


class GTAEnvironment(gym.Env):
    """
    GTA San Andreas environment for reinforcement learning.
    
    Action Space: Discrete(3)
        - 0: Go straight (W)
        - 1: Turn left (W + A)
        - 2: Turn right (W + D)
    
    Observation Space: Box(84, 84) - Grayscale image normalized to [0, 1]
    """
    
    metadata = {'render.modes': ['human', 'rgb_array']}
    
    def __init__(
        self,
        monitor_region: Optional[dict] = None,
        action_duration: float = 0.1,
        reset_delay: float = 0.5,
        reset_wait: float = 1.0,
        frame_skip: int = 1,
        use_frame_stack: bool = False,
        frame_stack_size: int = 4,
        # Reward function parameters
        motion_threshold: float = 0.015,
        motion_reward: float = 0.05,
        motion_penalty: float = -0.1,
        alignment_weight: float = 0.1,
        smoothness_reward: float = 0.02,
        smoothness_penalty: float = -0.02,
        crash_motion_threshold: float = 0.25,
        crash_penalty: float = -1.0,
        stuck_motion_threshold: float = 0.01,
        stuck_penalty: float = -0.5,
        motion_history_size: int = 10,
        max_steps: int = 1000,
        log_reward_components: bool = False,
        # Lane detection parameters
        lane_detection_enabled: bool = True,
        lane_hough_threshold: int = 50,
        lane_min_line_length: int = 30,
        lane_max_line_gap: int = 10,
        lane_reward_decay: float = 3.0
    ):
        """
        Initialize GTA environment.
        
        Args:
            monitor_region: Screen capture region dict (top, left, width, height)
            action_duration: Duration to hold keys (seconds)
            reset_delay: Delay between Y and X during reset (seconds)
            reset_wait: Wait time after teleport (seconds)
            frame_skip: Number of frames to skip between actions
            use_frame_stack: Whether to stack frames for temporal info
            frame_stack_size: Number of frames to stack if use_frame_stack=True
            motion_threshold: Motion threshold for forward motion reward
            motion_reward: Reward for forward motion
            motion_penalty: Penalty for lack of motion
            alignment_weight: Weight for road alignment reward
            smoothness_reward: Reward for smooth steering
            smoothness_penalty: Penalty for steering changes
            crash_motion_threshold: Motion threshold for crash detection
            crash_penalty: Penalty for crash
            stuck_motion_threshold: Motion threshold for stuck detection
            stuck_penalty: Penalty for being stuck
            motion_history_size: Size of motion history buffer
            max_steps: Maximum steps per episode
            log_reward_components: Whether to log individual reward components
        """
        super(GTAEnvironment, self).__init__()
        
        # Initialize components
        self.screen_capture = ScreenCapture(monitor_region)
        self.keyboard_controller = KeyboardController()
        
        # Environment parameters
        self.action_duration = action_duration
        self.reset_delay = reset_delay
        self.reset_wait = reset_wait
        self.frame_skip = frame_skip
        self.use_frame_stack = use_frame_stack
        self.frame_stack_size = frame_stack_size if use_frame_stack else 1
        
        # Reward function parameters
        self.motion_threshold = motion_threshold
        self.motion_reward = motion_reward
        self.motion_penalty = motion_penalty
        self.alignment_weight = alignment_weight
        self.smoothness_reward = smoothness_reward
        self.smoothness_penalty = smoothness_penalty
        self.crash_motion_threshold = crash_motion_threshold
        self.crash_penalty = crash_penalty
        self.stuck_motion_threshold = stuck_motion_threshold
        self.stuck_penalty = stuck_penalty
        self.motion_history_size = motion_history_size
        self.max_steps = max_steps
        self.log_reward_components = log_reward_components
        
        # Lane detection parameters
        self.lane_detection_enabled = lane_detection_enabled
        self.lane_hough_threshold = lane_hough_threshold
        self.lane_min_line_length = lane_min_line_length
        self.lane_max_line_gap = lane_max_line_gap
        self.lane_reward_decay = lane_reward_decay
        
        # Define action and observation spaces
        self.action_space = spaces.Discrete(3)
        
        if use_frame_stack:
            # Frame stacking: (frame_stack_size, 84, 84) - channel-first format for PyTorch
            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(frame_stack_size, 84, 84),
                dtype=np.float32
            )
        else:
            # Single frame: (1, 84, 84) - channel-first format for PyTorch/CnnPolicy
            self.observation_space = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(1, 84, 84),
                dtype=np.float32
            )
        
        # State tracking
        self.current_frame = None
        self.previous_frame = None
        self.frame_history = []
        self.last_action = None
        self.motion_history = deque(maxlen=motion_history_size)
        self.step_count = 0
        self.episode_count = 0
        self._done_from_reward = False  # Flag set by reward function
        
        # Peak detection history for temporal smoothing
        self.peak_history_size = 5  # Number of frames to average for peak detection
        self.peak_history = []
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment and return initial observation.
        
        Args:
            seed: Optional seed for random number generator
            options: Optional dictionary with reset options
        
        Returns:
            Tuple of (observation, info) where:
            - observation: Initial observation (84, 84) or (84, 84, frame_stack_size)
            - info: Dictionary with reset information
        """
        # Initialize RNG if seed is provided
        super().reset(seed=seed)
        
        # Release all keys
        self.keyboard_controller.release_all_keys()
        time.sleep(0.1)
        
        # Reset episode via teleport
        self.keyboard_controller.reset_episode(
            teleport_delay=self.reset_delay,
            wait_after_teleport=self.reset_wait
        )
        
        # Capture initial frame
        frame = self.screen_capture.capture_frame()
        self.current_frame = preprocess_frame(frame)
        self.previous_frame = None  # No previous frame on reset
        
        # Reset frame history
        self.frame_history = [self.current_frame.copy()]
        
        # Reset reward-related state
        self.last_action = None
        self.motion_history.clear()
        self._done_from_reward = False
        
        # Reset peak detection history
        self.peak_history = []
        
        # Update counters
        self.step_count = 0
        self.episode_count += 1
        
        # Prepare observation (channel-first format for PyTorch)
        if self.use_frame_stack:
            # Pad history if needed
            while len(self.frame_history) < self.frame_stack_size:
                self.frame_history.insert(0, self.current_frame.copy())
            # Stack along first dimension: (frame_stack_size, 84, 84)
            observation = np.stack(self.frame_history[-self.frame_stack_size:], axis=0)
        else:
            # Add channel dimension at the beginning: (84, 84) -> (1, 84, 84)
            observation = np.expand_dims(self.current_frame, axis=0)
        
        # Prepare info dict
        info = {
            'episode_count': self.episode_count,
            'step_count': self.step_count
        }
        
        return observation.astype(np.float32), info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0, 1, or 2)
        
        Returns:
            observation: Next observation
            reward: Reward for this step
            terminated: Whether episode terminated (reached terminal state)
            truncated: Whether episode was truncated (time limit, etc.)
            info: Additional information
        """
        # Execute action
        self.keyboard_controller.press_action(action, duration=self.action_duration)
        
        # Skip frames if needed
        for _ in range(self.frame_skip):
            time.sleep(0.01)  # Small delay between frames
        
        # Capture new frame
        frame = self.screen_capture.capture_frame()
        previous_frame = self.current_frame  # Store previous before updating
        self.current_frame = preprocess_frame(frame)
        
        # Update frame history
        self.frame_history.append(self.current_frame.copy())
        if len(self.frame_history) > self.frame_stack_size:
            self.frame_history.pop(0)
        
        # Compute reward (heuristic-based)
        reward, reward_info = self._compute_reward(previous_frame, action)
        
        # Update previous frame and last action for next step
        self.previous_frame = self.current_frame.copy()
        self.last_action = action
        
        # Check if episode is done
        done = self._is_done()
        
        # Determine terminated vs truncated
        # Terminated = reached terminal state (crash/stuck)
        # Truncated = time limit or other non-terminal end
        terminated = self._done_from_reward  # Crash or stuck = terminal state
        truncated = done and not terminated  # Time limit = truncated
        
        # Prepare observation (channel-first format for PyTorch)
        if self.use_frame_stack:
            # Pad history if needed
            while len(self.frame_history) < self.frame_stack_size:
                self.frame_history.insert(0, self.current_frame.copy())
            # Stack along first dimension: (frame_stack_size, 84, 84)
            observation = np.stack(self.frame_history[-self.frame_stack_size:], axis=0)
        else:
            # Add channel dimension at the beginning: (84, 84) -> (1, 84, 84)
            observation = np.expand_dims(self.current_frame, axis=0)
        
        # Update step count
        self.step_count += 1
        
        info = {
            'step_count': self.step_count,
            'episode_count': self.episode_count
        }
        
        # Add reward component breakdown if logging is enabled
        if self.log_reward_components:
            info.update(reward_info)
        
        return observation.astype(np.float32), reward, terminated, truncated, info
    
    def _detect_lanes(self) -> Tuple[float, Dict[str, Any]]:
        """
        Detect lane lines and calculate lane position reward.
        Uses Hough Line Transform + Edge Density Peaks (no color detection).
        
        Returns:
            (lane_reward, lane_info_dict)
        """
        lane_info = {}
        
        # Convert to uint8 for processing
        frame_uint8 = (self.current_frame * 255).astype(np.uint8)
        
        # Focus on bottom 50% of frame (where road/lanes are)
        height, width = frame_uint8.shape
        roi_top = int(height * 0.5)  # Start from 50% down
        roi_bottom = height
        roi = frame_uint8[roi_top:roi_bottom, :]
        roi_height, roi_width = roi.shape
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(roi, (5, 5), 0)
        
        # Try multiple Canny thresholds and use the one with best edge density
        edges_low = cv2.Canny(blurred, 30, 100)
        edges_med = cv2.Canny(blurred, 50, 150)
        edges_high = cv2.Canny(blurred, 100, 200)
        
        edge_density_low = np.sum(edges_low > 0) / edges_low.size
        edge_density_med = np.sum(edges_med > 0) / edges_med.size
        edge_density_high = np.sum(edges_high > 0) / edges_high.size
        
        # Choose edges with density between 5% and 30% (optimal range)
        if 0.05 <= edge_density_low <= 0.30:
            edges = edges_low
        elif 0.05 <= edge_density_med <= 0.30:
            edges = edges_med
        elif 0.05 <= edge_density_high <= 0.30:
            edges = edges_high
        else:
            # Use medium threshold as default
            edges = edges_med
        
        # METHOD 1: Try Hough Line Transform
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=self.lane_hough_threshold,
            minLineLength=self.lane_min_line_length,
            maxLineGap=self.lane_max_line_gap
        )
        
        left_lines = []
        right_lines = []
        all_hough_lines = []  # Store all lines for debugging
        hough_detected = False
        
        if lines is not None and len(lines) > 0:
            all_hough_lines = [(line[0][0], line[0][1], line[0][2], line[0][3]) for line in lines]
            
            # Store debug info about filtered lines
            filtered_out_horizontal = 0
            filtered_out_slope = 0
            filtered_out_position = 0
            
            for line in lines:
                 x1, y1, x2, y2 = line[0]
                 
                 # Calculate slope
                 if abs(x2 - x1) > 0:
                     slope = (y2 - y1) / (x2 - x1)
                 else:
                     slope = 999 if (y2 - y1) > 0 else -999
                 
                 # Accept ANY line based on position - very lenient
                 # Only filter out completely horizontal lines in the center (likely noise)
                 is_horizontal = abs(y2 - y1) < 2
                 
                 if x1 < roi_width * 0.5:  # Left half of image
                     if not (is_horizontal and abs(x1 - roi_width * 0.5) < 10):  # Skip horizontal lines near center
                         left_lines.append((x1, y1, x2, y2, slope))
                     else:
                         filtered_out_horizontal += 1
                 elif x1 > roi_width * 0.5:  # Right half of image
                     if not (is_horizontal and abs(x1 - roi_width * 0.5) < 10):  # Skip horizontal lines near center
                         right_lines.append((x1, y1, x2, y2, slope))
                     else:
                         filtered_out_horizontal += 1
                 else:
                     filtered_out_position += 1
            
            hough_detected = len(left_lines) > 0 or len(right_lines) > 0
            
            # Store debug info
            lane_info['hough_filtered_horizontal'] = filtered_out_horizontal
            lane_info['hough_filtered_slope'] = filtered_out_slope
            lane_info['hough_filtered_position'] = filtered_out_position
        
        # Store all Hough lines for debugging/visualization
        lane_info['all_hough_lines'] = all_hough_lines
        lane_info['raw_hough_count'] = len(all_hough_lines) if lines is not None else 0
        
        # METHOD 2: Edge Density Peak Detection (fallback/complement)
        # Sum edges vertically to find lane positions
        vertical_sum = np.sum(edges, axis=0)  # Sum along height dimension
        
        # Smooth the histogram to reduce noise (simple moving average)
        kernel_size = 5
        kernel = np.ones(kernel_size) / kernel_size
        vertical_sum_smooth = np.convolve(vertical_sum.astype(float), kernel, mode='same')
        
        # Temporal smoothing for peak detection
        self.peak_history.append(vertical_sum_smooth)
        if len(self.peak_history) > self.peak_history_size:
            self.peak_history.pop(0)
        
        # Average recent peak histograms
        avg_vertical_sum_smooth = np.mean(self.peak_history, axis=0)
        
        # Find peaks using simple local maxima with adaptive thresholding
        max_val = np.max(avg_vertical_sum_smooth)
        mean_val = np.mean(avg_vertical_sum_smooth)
        std_val = np.std(avg_vertical_sum_smooth)
        
        # Adaptive threshold: use statistical approach but cap it reasonably
        # Ensure threshold never exceeds 30% of max (more lenient than before)
        if max_val > 0:
            # Statistical threshold (mean + 1.5*std)
            stat_threshold = mean_val + 1.5 * std_val
            # Percentage threshold (25% of max - more lenient)
            pct_threshold = max_val * 0.25
            # Use the lower of the two, but cap at 30% of max to ensure we can detect peaks
            peak_threshold = min(stat_threshold, pct_threshold)
            peak_threshold = min(peak_threshold, max_val * 0.3)  # Never exceed 30% of max
        else:
            peak_threshold = 0
        
        # Minimum absolute value (at least 5% of max edge density - more lenient)
        min_absolute_threshold = max_val * 0.05 if max_val > 0 else 0
        
        peaks = []
        # Avoid edges: lanes shouldn't be at the very edge of the image
        edge_margin = max(roi_width // 10, 5)  # At least 5 pixels from edge
        
        for i in range(edge_margin, len(avg_vertical_sum_smooth) - edge_margin):
            val = avg_vertical_sum_smooth[i]
            
            # Must exceed both relative and absolute thresholds
            if val < peak_threshold or val < min_absolute_threshold:
                continue
            
            # Must be a local maximum (stronger than neighbors)
            if (val > avg_vertical_sum_smooth[i-1] and
                val > avg_vertical_sum_smooth[i+1] and
                val > avg_vertical_sum_smooth[i-2] and
                val > avg_vertical_sum_smooth[i+2]):
                peaks.append(i)
        
        # Filter peaks: remove peaks too close together (min distance = width/5, more lenient)
        min_peak_distance = max(roi_width // 5, 10)  # At least 10 pixels apart
        filtered_peaks = []
        for peak in sorted(peaks):
            if not filtered_peaks or abs(peak - filtered_peaks[-1]) >= min_peak_distance:
                filtered_peaks.append(peak)
        
        # If we have many peaks, prioritize strong and symmetric ones
        if len(filtered_peaks) > 4:
            # Score peaks by strength and symmetry
            center_x = roi_width / 2
            peak_scores = []
            for p in filtered_peaks:
                strength = avg_vertical_sum_smooth[p]
                # Bonus for peaks that have a symmetric partner
                symmetry_bonus = 0
                for other_p in filtered_peaks:
                    if other_p != p:
                        # Check if symmetric around center
                        expected_other = 2 * center_x - p
                        if abs(other_p - expected_other) < min_peak_distance:
                            symmetry_bonus = strength * 0.3  # 30% bonus for symmetry
                            break
                score = strength + symmetry_bonus
                peak_scores.append((p, score))
            
            # Keep top 4 peaks by score
            peak_scores.sort(key=lambda x: x[1], reverse=True)
            filtered_peaks = [p for p, _ in peak_scores[:4]]
            filtered_peaks.sort()
        
        # Classify peaks as left or right lanes
        left_peaks = [p for p in filtered_peaks if p < roi_width * 0.5]
        right_peaks = [p for p in filtered_peaks if p >= roi_width * 0.5]
        
        # Prefer symmetric lane pairs: if we have both left and right peaks,
        # try to match them symmetrically around center
        if len(left_peaks) > 0 and len(right_peaks) > 0:
            center_x = roi_width / 2
            matched_left = []
            matched_right = []
            
            # Try to find symmetric pairs
            for left_p in left_peaks:
                expected_right = 2 * center_x - left_p
                best_match = None
                best_dist = float('inf')
                for right_p in right_peaks:
                    dist = abs(right_p - expected_right)
                    if dist < best_dist and dist < min_peak_distance * 1.5:
                        best_dist = dist
                        best_match = right_p
                
                if best_match is not None:
                    matched_left.append(left_p)
                    matched_right.append(best_match)
            
            # Use matched pairs if we found any, otherwise use all peaks
            if len(matched_left) > 0:
                left_peaks = matched_left
                right_peaks = matched_right
        
        # Combine Hough and peak detection results
        left_lane_x = None
        right_lane_x = None
        
        # Calculate lane positions from Hough lines
        bottom_y = roi_height - 1
        
        if len(left_lines) > 0:
            left_xs = []
            for x1, y1, x2, y2, slope in left_lines:
                if abs(y2 - y1) > 0:
                    x_at_bottom = x1 + (bottom_y - y1) * (x2 - x1) / (y2 - y1)
                    if 0 <= x_at_bottom < roi_width:
                        left_xs.append(x_at_bottom)
            if left_xs:
                left_lane_x = np.mean(left_xs)
        
        if len(right_lines) > 0:
            right_xs = []
            for x1, y1, x2, y2, slope in right_lines:
                if abs(y2 - y1) > 0:
                    x_at_bottom = x1 + (bottom_y - y1) * (x2 - x1) / (y2 - y1)
                    if 0 <= x_at_bottom < roi_width:
                        right_xs.append(x_at_bottom)
            if right_xs:
                right_lane_x = np.mean(right_xs)
        
        # Prioritize detection: Hough lines > Edge peaks
        if left_lane_x is None and len(left_peaks) > 0:
            left_lane_x = np.mean(left_peaks)
        
        if right_lane_x is None and len(right_peaks) > 0:
            right_lane_x = np.mean(right_peaks)
        
        # Store detection info
        lane_info['hough_detected'] = hough_detected
        lane_info['peak_detected'] = len(filtered_peaks) > 0
        lane_info['detected_lines'] = {
            'left': left_lines,
            'right': right_lines
        }
        lane_info['left_lines_count'] = len(left_lines)
        lane_info['right_lines_count'] = len(right_lines)
        lane_info['detected_peaks'] = filtered_peaks
        lane_info['left_peaks'] = left_peaks
        lane_info['right_peaks'] = right_peaks
        # Store peak detection stats for debugging
        if len(avg_vertical_sum_smooth) > 0:
            max_val = np.max(avg_vertical_sum_smooth)
            mean_val = np.mean(avg_vertical_sum_smooth)
            std_val = np.std(avg_vertical_sum_smooth)
            lane_info['peak_max_val'] = max_val
            lane_info['peak_mean_val'] = mean_val
            # Calculate threshold same way as above
            if max_val > 0:
                stat_threshold = mean_val + 1.5 * std_val
                pct_threshold = max_val * 0.25
                threshold = min(stat_threshold, pct_threshold)
                threshold = min(threshold, max_val * 0.3)
            else:
                threshold = 0
            lane_info['peak_threshold'] = threshold
            lane_info['peak_count_before_filter'] = len(peaks)
            lane_info['peak_count_after_filter'] = len(filtered_peaks)
        
        lane_info['left_lane_x'] = left_lane_x
        lane_info['right_lane_x'] = right_lane_x
        
        # Calculate lane center and car position
        car_position = roi_width // 2
        
        lanes_detected = left_lane_x is not None or right_lane_x is not None
        lane_info['lanes_detected'] = lanes_detected
        
        if not lanes_detected:
            lane_info['lane_center'] = None
            lane_info['car_position'] = car_position
            lane_info['distance_from_center'] = 0.0
            lane_info['lane_reward'] = 0.0
            return 0.0, lane_info
        
        if left_lane_x is not None and right_lane_x is not None:
            # Both lanes detected
            lane_center = (left_lane_x + right_lane_x) / 2
            lane_width = abs(right_lane_x - left_lane_x)
            
            distance_from_center = abs(car_position - lane_center)
            normalized_distance = distance_from_center / lane_width if lane_width > 0 else 0
            
            lane_reward = np.exp(-normalized_distance * self.lane_reward_decay)
            
            lane_info['lane_center'] = lane_center
            lane_info['lane_width'] = lane_width
            lane_info['car_position'] = car_position
            lane_info['distance_from_center'] = normalized_distance
            lane_info['lane_reward'] = lane_reward
            
            return lane_reward, lane_info
            
        elif left_lane_x is not None:
            # Only left lane detected
            assumed_lane_width = roi_width * 0.3
            lane_center = left_lane_x + assumed_lane_width / 2
            
            distance_from_center = abs(car_position - lane_center)
            normalized_distance = distance_from_center / assumed_lane_width
            
            lane_reward = np.exp(-normalized_distance * self.lane_reward_decay)
            
            lane_info['lane_center'] = lane_center
            lane_info['lane_width'] = assumed_lane_width
            lane_info['car_position'] = car_position
            lane_info['distance_from_center'] = normalized_distance
            lane_info['lane_reward'] = lane_reward
            
            return lane_reward, lane_info
            
        elif right_lane_x is not None:
            # Only right lane detected
            assumed_lane_width = roi_width * 0.3
            lane_center = right_lane_x - assumed_lane_width / 2
            
            distance_from_center = abs(car_position - lane_center)
            normalized_distance = distance_from_center / assumed_lane_width
            
            lane_reward = np.exp(-normalized_distance * self.lane_reward_decay)
            
            lane_info['lane_center'] = lane_center
            lane_info['lane_width'] = assumed_lane_width
            lane_info['car_position'] = car_position
            lane_info['distance_from_center'] = normalized_distance
            lane_info['lane_reward'] = lane_reward
            
            return lane_reward, lane_info
        
        else:
            # Should not reach here, but just in case
            lane_info['lane_center'] = None
            lane_info['car_position'] = car_position
            lane_info['distance_from_center'] = 0.0
            lane_info['lane_reward'] = 0.0
            return 0.0, lane_info
    
    def _compute_reward(self, previous_frame: Optional[np.ndarray], action: int) -> Tuple[float, Dict[str, Any]]:
        """
        Compute reward based on 4-component heuristic system.
        
        Components:
        1. Forward motion reward (prevents stopping)
        2. Road alignment reward (stays centered)
        3. Steering smoothness reward (prevents zig-zag)
        4. Crash/stuck penalty (ends bad episodes)
        
        Args:
            previous_frame: Previous frame for motion calculation (None on first step)
            action: Current action taken
        
        Returns:
            Tuple of (reward, info_dict) where info_dict contains component breakdown
        """
        reward_info = {}
        
        # Initialize reward components
        r_motion = 0.0
        r_align = 0.0
        r_smooth = 0.0
        r_crash = 0.0
        done = False
        
        # 1. Forward Motion Reward
        if previous_frame is not None:
            # Calculate motion as mean absolute difference between frames
            motion = np.mean(np.abs(self.current_frame - previous_frame))
            self.motion_history.append(motion)
            
            if motion > self.motion_threshold:
                r_motion = self.motion_reward
            else:
                r_motion = self.motion_penalty
            
            reward_info['motion'] = motion
            reward_info['r_motion'] = r_motion
            
            # 4. Crash Detection (large sudden visual change)
            if motion > self.crash_motion_threshold:
                r_crash = self.crash_penalty
                done = True
                reward_info['crash_reason'] = 'large_motion'
            
            # 4. Stuck Detection (long-term low motion)
            if len(self.motion_history) >= self.motion_history_size:
                avg_motion = np.mean(list(self.motion_history))
                if avg_motion < self.stuck_motion_threshold:
                    r_crash = self.stuck_penalty
                    done = True
                    reward_info['crash_reason'] = 'stuck'
                    reward_info['avg_motion'] = avg_motion
        else:
            # First step: no motion calculation
            reward_info['motion'] = 0.0
            reward_info['r_motion'] = 0.0
        
        # 2. Road Alignment Reward (using lane detection)
        frame_uint8 = (self.current_frame * 255).astype(np.uint8)
        
        # Try lane detection first (more accurate when lanes are visible)
        if self.lane_detection_enabled:
            lane_reward, lane_info = self._detect_lanes()
        else:
            lane_reward = 0.0
            lane_info = {'lanes_detected': False}
        
        # Fallback: edge-based alignment (for when lanes aren't clear)
        edges = cv2.Canny(frame_uint8, 50, 150)
        height = edges.shape[0]
        bottom_half = edges[height // 2:, :]
        width = bottom_half.shape[1]
        left_half = bottom_half[:, :width // 2]
        right_half = bottom_half[:, width // 2:]
        left_density = np.sum(left_half)
        right_density = np.sum(right_half)
        total_density = left_density + right_density
        
        if total_density > 0:
            imbalance = abs(left_density - right_density) / total_density
            edge_alignment = 1.0 - imbalance
        else:
            edge_alignment = 0.5  # Neutral score
        
        # Combine lane detection reward with edge-based alignment
        # Lane detection is more accurate when lanes are visible
        # Edge alignment is fallback when lanes aren't clear
        if lane_info['lanes_detected']:
            # Use lane detection reward (more accurate)
            r_align = self.alignment_weight * lane_reward
            alignment_score = lane_reward
        else:
            # Fallback to edge-based alignment
            r_align = self.alignment_weight * edge_alignment
            alignment_score = edge_alignment
        
        reward_info['left_density'] = left_density
        reward_info['right_density'] = right_density
        reward_info['alignment'] = alignment_score
        reward_info['r_align'] = r_align
        
        # Add lane detection info
        reward_info.update({
            'lanes_detected': lane_info['lanes_detected'],
            'lane_center': lane_info.get('lane_center'),
            'left_lane_x': lane_info.get('left_lane_x'),
            'right_lane_x': lane_info.get('right_lane_x'),
            'distance_from_center': lane_info.get('distance_from_center', 0.0),
            'lane_reward': lane_info.get('lane_reward', 0.0),
            'detected_lines': lane_info.get('detected_lines', {})
        })
        
        # 3. Steering Smoothness Reward
        if self.last_action is not None:
            if action == self.last_action:
                r_smooth = self.smoothness_reward
            else:
                r_smooth = self.smoothness_penalty
        else:
            # First action: no smoothness calculation
            r_smooth = 0.0
        
        reward_info['r_smooth'] = r_smooth
        reward_info['r_crash'] = r_crash
        
        # Calculate total reward
        total_reward = r_motion + r_align + r_smooth + r_crash
        
        # Set done flag if crash/stuck detected
        if done:
            self._done_from_reward = True
        
        reward_info['total_reward'] = total_reward
        
        return total_reward, reward_info
    
    def _is_done(self) -> bool:
        """
        Check if episode should end.
        
        Returns:
            True if episode is done, False otherwise
        """
        # Check if reward function signaled done (crash/stuck)
        if self._done_from_reward:
            return True
        
        # Check step limit
        if self.step_count >= self.max_steps:
            return True
        
        return False
    
    def render(self, mode: str = 'human'):
        """
        Render the environment.
        
        Args:
            mode: 'human' or 'rgb_array'
        """
        if mode == 'rgb_array':
            if self.current_frame is not None:
                # Convert normalized frame back to uint8 for display
                frame_display = (self.current_frame * 255).astype(np.uint8)
                return frame_display
        elif mode == 'human':
            # For human mode, we could display the frame
            # For now, just return None
            pass
    
    def close(self):
        """Close the environment and release resources."""
        self.keyboard_controller.release_all_keys()
        self.screen_capture.close()
    
    def get_screen_region(self) -> dict:
        """Get the current screen capture region."""
        return self.screen_capture.get_region()
    
    def set_screen_region(self, top: int, left: int, width: int, height: int):
        """Set the screen capture region."""
        self.screen_capture.set_region(top, left, width, height)

