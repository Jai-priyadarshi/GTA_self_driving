"""
Custom callback for live training visualization.
Shows game frames, edge detection, and reward components during training.
"""

import numpy as np
import cv2
from stable_baselines3.common.callbacks import BaseCallback
from collections import deque


class TrainingVisualizerCallback(BaseCallback):
    """
    Callback for visualizing training progress in real-time.
    Shows game frames, edge detection, reward components, and training stats.
    """
    
    def __init__(
        self,
        update_freq: int = 10,
        window_size: tuple = (672, 672),
        position: str = 'top-right',
        verbose: int = 0
    ):
        """
        Initialize training visualizer callback.
        
        Args:
            update_freq: Update visualization every N steps
            window_size: Size of visualization window (width, height)
            position: Window position ('top-right', 'top-left', 'bottom-right', 'bottom-left')
            verbose: Verbosity level
        """
        super(TrainingVisualizerCallback, self).__init__(verbose)
        self.update_freq = update_freq
        self.window_size = window_size
        self.position = position
        self.window_name = 'Training Visualization'
        
        # Statistics tracking
        self.reward_history = deque(maxlen=100)
        self.episode_rewards = deque(maxlen=50)
        self.episode_lengths = deque(maxlen=50)
        
        # Current state
        self.current_obs = None
        self.current_info = None
        
        # Window setup flag
        self.window_created = False
    
    def _setup_window(self):
        """Setup visualization window."""
        cv2.destroyAllWindows()
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.window_size[0], self.window_size[1])
        
        # Position window
        screen_width = 1920
        screen_height = 1080
        try:
            import mss
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                screen_width = monitor['width']
                screen_height = monitor['height']
        except:
            pass
        
        if self.position == 'top-right':
            x_pos = screen_width - self.window_size[0] - 20
            y_pos = 20
        elif self.position == 'top-left':
            x_pos = 20
            y_pos = 20
        elif self.position == 'bottom-right':
            x_pos = screen_width - self.window_size[0] - 20
            y_pos = screen_height - self.window_size[1] - 20
        else:  # bottom-left
            x_pos = 20
            y_pos = screen_height - self.window_size[1] - 20
        
        cv2.moveWindow(self.window_name, x_pos, y_pos)
        self.window_created = True
    
    def _on_training_start(self) -> None:
        """Called when training starts."""
        self._setup_window()
        print(f"\nTraining visualization enabled (updates every {self.update_freq} steps)")
        print("Press 'q' in the visualization window to disable visualization")
    
    def _get_current_observation(self):
        """Get current observation from environment."""
        try:
            # Direct access to unwrapped environment (most reliable)
            if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                unwrapped = self.training_env.envs[0].unwrapped
                if hasattr(unwrapped, 'current_frame') and unwrapped.current_frame is not None:
                    frame = unwrapped.current_frame
                    if unwrapped.use_frame_stack:
                        if len(unwrapped.frame_history) >= unwrapped.frame_stack_size:
                            return np.stack(
                                unwrapped.frame_history[-unwrapped.frame_stack_size:], 
                                axis=0
                            )
                    else:
                        return np.expand_dims(frame, axis=0)
        except:
            pass
        
        # Fallback: try rollout buffer
        try:
            if hasattr(self.model, 'rollout_buffer') and self.model.rollout_buffer is not None:
                obs_buffer = self.model.rollout_buffer.observations
                if obs_buffer is not None and len(obs_buffer) > 0:
                    if len(obs_buffer.shape) == 4:  # (n_steps, n_envs, C, H, W)
                        return obs_buffer[-1, 0]
                    elif len(obs_buffer.shape) == 3:
                        return obs_buffer[-1]
        except:
            pass
        
        return None
    
    def _on_step(self) -> bool:
        """Called at each step during training."""
        # Get current observation
        self.current_obs = self._get_current_observation()
        
        # Update statistics from episode info
        if 'episode' in self.locals:
            episode_info = self.locals['episode']
            if 'r' in episode_info:
                self.episode_rewards.append(episode_info['r'])
            if 'l' in episode_info:
                self.episode_lengths.append(episode_info['l'])
        
        # Update visualization periodically
        if self.num_timesteps % self.update_freq == 0:
            self._update_visualization()
        
        # Check for window close
        if self.window_created:
            try:
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    self.window_created = False
                    cv2.destroyAllWindows()
            except:
                pass
        
        return True
    
    def _update_visualization(self):
        """Update the visualization window."""
        if not self.window_created:
            return
        
        # Get fresh observation
        self.current_obs = self._get_current_observation()
        
        if self.current_obs is None:
            # Still no observation, show placeholder
            try:
                placeholder = np.zeros((84, 84), dtype=np.uint8)
                placeholder_rgb = cv2.cvtColor(placeholder, cv2.COLOR_GRAY2RGB)
                placeholder_large = cv2.resize(placeholder_rgb, (336, 336), interpolation=cv2.INTER_NEAREST)
                cv2.putText(placeholder_large, "Waiting for observation...", 
                           (10, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                cv2.imshow(self.window_name, placeholder_large)
                cv2.waitKey(1)
            except:
                pass
            return
        
        try:
            # Get observation (handle channel-first format: (C, H, W) or (frame_stack, H, W))
            obs = self.current_obs
            if len(obs.shape) == 3:
                if obs.shape[0] == 1:
                    # Single channel: (1, 84, 84) -> (84, 84)
                    obs = obs.squeeze(axis=0)
                elif obs.shape[0] > 1:
                    # Stacked frames: (frame_stack, 84, 84) -> use last frame -> (84, 84)
                    obs = obs[-1, :, :]
            
            # Convert to display format
            frame_display = (obs * 255).astype(np.uint8)
            frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_GRAY2RGB)
            
            # Compute edges for visualization (same as reward function)
            edges = cv2.Canny(frame_display, 50, 150)
            
            # Overlay orange edges
            frame_with_edges = frame_rgb.copy()
            edge_mask = edges > 0
            frame_with_edges[edge_mask] = [0, 165, 255]  # Orange edges (BGR)
            
            # Draw split lines
            height = frame_with_edges.shape[0]
            width = frame_with_edges.shape[1]
            
            # Horizontal line: top/bottom split
            cv2.line(frame_with_edges, (0, height // 2), (width, height // 2),
                    (0, 255, 255), 1)  # Cyan
            
            # Vertical line: left/right split
            cv2.line(frame_with_edges, (width // 2, height // 2), (width // 2, height),
                    (255, 0, 255), 2)  # Magenta
            
            # Draw detected lane lines (if available from info)
            # Note: We need to get lane info from the environment
            # Only visualize lanes if lane detection is enabled
            try:
                if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                    unwrapped = self.training_env.envs[0].unwrapped
                    # Check if lane detection is enabled
                    if hasattr(unwrapped, 'lane_detection_enabled') and unwrapped.lane_detection_enabled:
                        if hasattr(unwrapped, 'current_frame') and unwrapped.current_frame is not None:
                            # Re-run lane detection for visualization
                            lane_reward, lane_info = unwrapped._detect_lanes()
                            
                            if lane_info['lanes_detected']:
                                roi_top = int(height * 0.4)
                                
                                # Draw left lane lines (blue)
                                if 'left' in lane_info.get('detected_lines', {}) and len(lane_info['detected_lines']['left']) > 0:
                                    for line_data in lane_info['detected_lines']['left']:
                                        if len(line_data) >= 4:
                                            x1, y1, x2, y2 = line_data[0], line_data[1], line_data[2], line_data[3]
                                            y1_abs = int(y1 + roi_top)
                                            y2_abs = int(y2 + roi_top)
                                            cv2.line(frame_with_edges, (int(x1), y1_abs), (int(x2), y2_abs), 
                                                    (255, 0, 0), 2)  # Blue
                                
                                # Draw right lane lines (red)
                                if 'right' in lane_info.get('detected_lines', {}) and len(lane_info['detected_lines']['right']) > 0:
                                    for line_data in lane_info['detected_lines']['right']:
                                        if len(line_data) >= 4:
                                            x1, y1, x2, y2 = line_data[0], line_data[1], line_data[2], line_data[3]
                                            y1_abs = int(y1 + roi_top)
                                            y2_abs = int(y2 + roi_top)
                                            cv2.line(frame_with_edges, (int(x1), y1_abs), (int(x2), y2_abs), 
                                                    (0, 0, 255), 2)  # Red
                                
                                # Draw lane center (green)
                                if lane_info.get('lane_center') is not None:
                                    lane_center_x = int(lane_info['lane_center'])
                                    cv2.line(frame_with_edges, 
                                             (lane_center_x, roi_top), 
                                             (lane_center_x, height),
                                             (0, 255, 0), 2)  # Green
                                
                                # Draw car position (yellow)
                                if lane_info.get('car_position') is not None:
                                    car_x = int(lane_info['car_position'])
                                    cv2.circle(frame_with_edges, 
                                               (car_x, height - 10), 
                                               5, (0, 255, 255), -1)  # Yellow
                                
                                # Draw lane boundaries at bottom
                                if lane_info.get('left_lane_x') is not None:
                                    left_x = int(lane_info['left_lane_x'])
                                    cv2.circle(frame_with_edges, (left_x, height - 5), 3, (255, 100, 0), -1)
                                
                                if lane_info.get('right_lane_x') is not None:
                                    right_x = int(lane_info['right_lane_x'])
                                    cv2.circle(frame_with_edges, (right_x, height - 5), 3, (0, 100, 255), -1)
            except:
                pass  # Silently fail if lane detection fails
            
            # Calculate edge densities
            bottom_half_edges = edges[height // 2:, :]
            left_half = bottom_half_edges[:, :width // 2]
            right_half = bottom_half_edges[:, width // 2:]
            left_density = np.sum(left_half > 0)
            right_density = np.sum(right_half > 0)
            
            # Color overlay for balance
            overlay = frame_with_edges.copy()
            if left_density + right_density > 0:
                balance = right_density / (left_density + right_density)
                if abs(balance - 0.5) < 0.1:
                    left_color = (0, 200, 0)  # Green
                    right_color = (0, 200, 0)
                else:
                    left_color = (0, 0, 200) if balance < 0.5 else (200, 0, 0)
                    right_color = (200, 0, 0) if balance < 0.5 else (0, 0, 200)
                
                cv2.rectangle(overlay, (0, height // 2), (width // 2, height), left_color, -1)
                cv2.rectangle(overlay, (width // 2, height // 2), (width, height), right_color, -1)
                cv2.addWeighted(overlay, 0.15, frame_with_edges, 0.85, 0, frame_with_edges)
            
            # Resize for display
            frame_large = cv2.resize(frame_with_edges, (336, 336), interpolation=cv2.INTER_NEAREST)
            
            # Add training statistics overlay
            y_offset = 20
            
            # Training progress
            total_steps = self.locals.get('total_timesteps', 0)
            progress = (self.num_timesteps / total_steps * 100) if total_steps > 0 else 0
            cv2.putText(frame_large, f"Steps: {self.num_timesteps:,} ({progress:.1f}%)",
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            y_offset += 25
            
            # Episode statistics
            if len(self.episode_rewards) > 0:
                avg_reward = np.mean(self.episode_rewards)
                avg_length = np.mean(self.episode_lengths)
                cv2.putText(frame_large, f"Episodes: {len(self.episode_rewards)}",
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Avg Reward: {avg_reward:.2f}",
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Avg Length: {avg_length:.1f}",
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
            
            # Lane detection info (if available and enabled)
            try:
                if hasattr(self.training_env, 'envs') and len(self.training_env.envs) > 0:
                    unwrapped = self.training_env.envs[0].unwrapped
                    # Only show lane info if lane detection is enabled
                    if hasattr(unwrapped, 'lane_detection_enabled') and unwrapped.lane_detection_enabled:
                        if hasattr(unwrapped, '_detect_lanes'):
                            lane_reward, lane_info = unwrapped._detect_lanes()
                            if lane_info['lanes_detected']:
                                cv2.putText(frame_large, f"Lanes: Detected",
                                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                                y_offset += 18
                                if lane_info.get('distance_from_center') is not None:
                                    dist_text = f"Dist: {lane_info['distance_from_center']:.3f}"
                                    cv2.putText(frame_large, dist_text,
                                               (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
                                    y_offset += 18
            except:
                pass
            
            # Edge information
            cv2.putText(frame_large, f"Edges: L={left_density} R={right_density}",
                       (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y_offset += 20
            
            # Learning rate
            if hasattr(self.model, 'lr_schedule'):
                lr = self.model.lr_schedule(self.model._current_progress_remaining)
                cv2.putText(frame_large, f"LR: {lr:.2e}",
                           (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
            # Display frame (non-blocking)
            cv2.imshow(self.window_name, frame_large)
            # Use waitKey with timeout to prevent blocking
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                # User pressed 'q' to quit visualization
                cv2.destroyWindow(self.window_name)
                self.window_created = False
                if self.verbose > 0:
                    print("\nVisualization disabled by user (pressed 'q')")
            
        except Exception as e:
            # Log error but don't crash training
            if self.verbose > 0:
                print(f"Visualization error (non-critical): {e}")
            # Try to keep window alive even if update fails
            try:
                cv2.waitKey(1)
            except:
                pass
    
    def _on_training_end(self) -> None:
        """Called when training ends."""
        if self.window_created:
            cv2.destroyAllWindows()
            self.window_created = False

