"""
Test script to verify the reward function implementation.
Tests reward components and visualizes reward breakdown.
"""

import numpy as np
import cv2
import time
from src import GTAEnvironment


def test_reward_components():
    """Test the reward function with logging enabled."""
    print("=" * 60)
    print("Testing Reward Function Components")
    print("=" * 60)
    print("\nMake sure GTA San Andreas is running and focused.")
    print("Starting in 10 seconds...\n")
    
    # 10 second delay before starting
    for i in range(10, 0, -1):
        print(f"Starting in {i} seconds...", end='\r')
        time.sleep(1)
    print("\n")
    
    # Create environment with reward logging enabled
    env = GTAEnvironment(
        monitor_region=None,
        action_duration=0.1,
        reset_delay=0.5,
        reset_wait=1.0,
        frame_skip=1,
        use_frame_stack=False,
        log_reward_components=True  # Enable reward component logging
    )
    
    print("Resetting environment...")
    obs, info = env.reset()
    print(f"Initial observation shape: {obs.shape}\n")
    
    print("Running 20 test steps...")
    print("-" * 60)
    
    total_reward = 0.0
    reward_history = []
    
    for step in range(20):
        # Alternate actions to test smoothness penalty
        if step % 3 == 0:
            action = 0  # Straight
        elif step % 3 == 1:
            action = 1  # Left
        else:
            action = 2  # Right
        
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += reward
        reward_history.append(reward)
        
        # Print reward breakdown
        print(f"Step {step + 1:2d} | Action: {action} | Total Reward: {reward:7.4f}", end="")
        
        if 'r_motion' in info:
            print(f" | Motion: {info.get('motion', 0):.4f} (r={info['r_motion']:6.3f})", end="")
        if 'r_align' in info:
            print(f" | Align: {info.get('alignment', 0):.3f} (r={info['r_align']:6.3f})", end="")
        if 'r_smooth' in info:
            print(f" | Smooth: {info['r_smooth']:6.3f}", end="")
        if 'r_crash' in info and info['r_crash'] != 0:
            print(f" | CRASH: {info['r_crash']:6.3f} ({info.get('crash_reason', 'unknown')})", end="")
        
        print()
        
        if done:
            print(f"\nEpisode ended at step {step + 1}")
            break
        
        time.sleep(0.05)  # Small delay for readability
    
    print("-" * 60)
    print(f"\nSummary:")
    print(f"  Total steps: {len(reward_history)}")
    print(f"  Total reward: {total_reward:.4f}")
    print(f"  Average reward per step: {np.mean(reward_history):.4f}")
    print(f"  Min reward: {np.min(reward_history):.4f}")
    print(f"  Max reward: {np.max(reward_history):.4f}")
    
    env.close()
    print("\nTest completed!")


def visualize_reward_breakdown():
    """Visualize reward components over time."""
    print("=" * 60)
    print("Visualizing Reward Breakdown")
    print("=" * 60)
    print("\nMake sure GTA San Andreas is running and focused.")
    print("Starting in 10 seconds...\n")
    
    # 10 second delay before starting
    for i in range(10, 0, -1):
        print(f"Starting in {i} seconds...", end='\r')
        time.sleep(1)
    print("\n")
    
    # Clean up any existing windows first
    cv2.destroyAllWindows()
    
    env = GTAEnvironment(
        monitor_region=None,
        log_reward_components=True
    )
    
    obs, info = env.reset()
    print("Environment reset. Starting visualization...")
    print("Press 'q' in the video window to quit.")
    print("Make sure the 'Reward Visualization' window is visible!\n")
    
    # Create named window with flags to ensure visibility
    window_name = 'Reward Visualization'
    window_width = 672
    window_height = 672
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, window_width, window_height)
    
    # Position window in top-right corner
    # Get screen dimensions (approximate, can adjust if needed)
    screen_width = 1920  # Default, adjust if your screen is different
    try:
        import mss
        with mss.mss() as sct:
            monitor = sct.monitors[1]  # Primary monitor
            screen_width = monitor['width']
    except:
        pass  # Use default if mss fails
    
    # Calculate top-right position
    x_pos = screen_width - window_width - 20  # 20px margin from right edge
    y_pos = 20  # 20px margin from top
    
    cv2.moveWindow(window_name, x_pos, y_pos)
    
    step = 0
    try:
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Handle channel-first format: (C, H, W) or (frame_stack, H, W)
            if len(obs.shape) == 3:
                if obs.shape[0] == 1:
                    # Single channel: (1, 84, 84) -> (84, 84)
                    obs_2d = obs.squeeze(axis=0)
                else:
                    # Stacked frames: (frame_stack, 84, 84) -> use last frame -> (84, 84)
                    obs_2d = obs[-1, :, :]
            else:
                obs_2d = obs
            
            # Create visualization
            frame_display = (obs_2d * 255).astype(np.uint8)
            frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_GRAY2RGB)
            
            # Compute edges for visualization (same as reward function)
            edges = cv2.Canny(frame_display, 50, 150)
            edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            
            # Overlay edges on frame (orange edges on original)
            # Blend edges: where edges exist, make them orange
            frame_with_edges = frame_rgb.copy()
            edge_mask = edges > 0
            frame_with_edges[edge_mask] = [0, 165, 255]  # Orange edges (BGR format)
            
            # Draw split lines for visualization
            height = frame_with_edges.shape[0]
            width = frame_with_edges.shape[1]
            
            # Horizontal line: top half / bottom half split
            cv2.line(frame_with_edges, (0, height // 2), (width, height // 2), 
                    (0, 255, 255), 1)  # Cyan line
            
            # Vertical line: left / right split (only in bottom half)
            cv2.line(frame_with_edges, (width // 2, height // 2), (width // 2, height), 
                    (255, 0, 255), 2)  # Magenta line (thicker)
            
            # Draw detected lane lines and lane center
            if 'detected_lines' in info and info['detected_lines']:
                roi_top = int(height * 0.4)
                
                # Draw left lane lines (blue)
                if 'left' in info['detected_lines'] and len(info['detected_lines']['left']) > 0:
                    for line_data in info['detected_lines']['left']:
                        if len(line_data) >= 4:
                            x1, y1, x2, y2 = line_data[0], line_data[1], line_data[2], line_data[3]
                            # Adjust y coordinates for ROI offset
                            y1_abs = int(y1 + roi_top)
                            y2_abs = int(y2 + roi_top)
                            cv2.line(frame_with_edges, (int(x1), y1_abs), (int(x2), y2_abs), 
                                    (255, 0, 0), 2)  # Blue for left lane
                
                # Draw right lane lines (red)
                if 'right' in info['detected_lines'] and len(info['detected_lines']['right']) > 0:
                    for line_data in info['detected_lines']['right']:
                        if len(line_data) >= 4:
                            x1, y1, x2, y2 = line_data[0], line_data[1], line_data[2], line_data[3]
                            y1_abs = int(y1 + roi_top)
                            y2_abs = int(y2 + roi_top)
                            cv2.line(frame_with_edges, (int(x1), y1_abs), (int(x2), y2_abs), 
                                    (0, 0, 255), 2)  # Red for right lane
                
                # Draw lane center line (green)
                if 'lane_center' in info and info['lane_center'] is not None:
                    lane_center_x = int(info['lane_center'])
                    cv2.line(frame_with_edges, 
                             (lane_center_x, roi_top), 
                             (lane_center_x, height),
                             (0, 255, 0), 2)  # Green line for lane center
                
                # Draw car position (yellow dot)
                if 'car_position' in info and info['car_position'] is not None:
                    car_x = int(info['car_position'])
                    cv2.circle(frame_with_edges, 
                               (car_x, height - 10), 
                               5, (0, 255, 255), -1)  # Yellow dot for car
                
                # Draw left and right lane boundaries at bottom (if detected)
                if 'left_lane_x' in info and info['left_lane_x'] is not None:
                    left_x = int(info['left_lane_x'])
                    cv2.circle(frame_with_edges, (left_x, height - 5), 3, (255, 100, 0), -1)  # Light blue
                
                if 'right_lane_x' in info and info['right_lane_x'] is not None:
                    right_x = int(info['right_lane_x'])
                    cv2.circle(frame_with_edges, (right_x, height - 5), 3, (0, 100, 255), -1)  # Light red
            
            # Calculate edge densities for visual feedback
            bottom_half_edges = edges[height // 2:, :]
            left_half = bottom_half_edges[:, :width // 2]
            right_half = bottom_half_edges[:, width // 2:]
            left_density = np.sum(left_half > 0)
            right_density = np.sum(right_half > 0)
            
            # Add color overlay to left/right regions based on density
            # More transparent overlay, just for visual reference
            overlay = frame_with_edges.copy()
            if left_density + right_density > 0:
                # Calculate balance (0 = all left, 1 = all right, 0.5 = balanced)
                balance = right_density / (left_density + right_density)
                
                # Color code: green = balanced, red = unbalanced
                if abs(balance - 0.5) < 0.1:  # Balanced (within 10%)
                    left_color = (0, 200, 0)  # Green
                    right_color = (0, 200, 0)  # Green
                else:
                    left_color = (0, 0, 200) if balance < 0.5 else (200, 0, 0)  # Blue if left-heavy, Red if right-heavy
                    right_color = (200, 0, 0) if balance < 0.5 else (0, 0, 200)
                
                # Draw semi-transparent rectangles
                cv2.rectangle(overlay, (0, height // 2), (width // 2, height), 
                            left_color, -1)
                cv2.rectangle(overlay, (width // 2, height // 2), (width, height), 
                            right_color, -1)
                cv2.addWeighted(overlay, 0.15, frame_with_edges, 0.85, 0, frame_with_edges)
            
            # Resize frame for better visibility (4x larger)
            frame_large = cv2.resize(frame_with_edges, (336, 336), interpolation=cv2.INTER_NEAREST)
            
            # Add text overlay with reward info (on larger frame)
            y_offset = 25
            cv2.putText(frame_large, f"Step: {step}", (15, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 30
            
            if 'r_motion' in info:
                motion_text = f"Motion: {info.get('motion', 0):.4f} (r={info['r_motion']:.3f})"
                cv2.putText(frame_large, motion_text, 
                           (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
            
            if 'r_align' in info:
                align_text = f"Align: {info.get('alignment', 0):.3f} (r={info['r_align']:.3f})"
                cv2.putText(frame_large, align_text, 
                           (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
                
                # Add lane detection info if available
                if 'lanes_detected' in info:
                    if info['lanes_detected']:
                        lane_text = f"Lanes: Detected"
                        cv2.putText(frame_large, lane_text, 
                                   (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                        y_offset += 20
                        if 'distance_from_center' in info:
                            dist_text = f"Dist from center: {info['distance_from_center']:.3f}"
                            cv2.putText(frame_large, dist_text, 
                                       (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                            y_offset += 20
                    else:
                        lane_text = f"Lanes: Not detected"
                        cv2.putText(frame_large, lane_text, 
                                   (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                        y_offset += 20
                
                # Add edge density info if available
                if 'left_density' in info and 'right_density' in info:
                    density_text = f"Edges: L={info['left_density']} R={info['right_density']}"
                    cv2.putText(frame_large, density_text, 
                               (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
                    y_offset += 20
            
            if 'r_smooth' in info:
                smooth_text = f"Smooth: {info['r_smooth']:.3f}"
                cv2.putText(frame_large, smooth_text, 
                           (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
            
            if 'r_crash' in info and info['r_crash'] != 0:
                crash_text = f"CRASH: {info['r_crash']:.3f}"
                cv2.putText(frame_large, crash_text, 
                           (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                y_offset += 25
            
            reward_text = f"Total Reward: {reward:.4f}"
            cv2.putText(frame_large, reward_text, 
                       (15, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Display the frame
            cv2.imshow(window_name, frame_large)
            
            # Check for 'q' key press
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q'):
                print("\nQuitting visualization...")
                break
            
            # Also check if window was closed
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("\nWindow was closed. Exiting...")
                break
            
            step += 1
            if done:
                print("Episode ended, resetting...")
                obs, info = env.reset()
                step = 0
            
            # Print status every 10 steps
            if step % 10 == 0:
                print(f"Step {step} | Reward: {reward:.4f} | Motion: {info.get('motion', 0):.4f} | Align: {info.get('alignment', 0):.3f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        cv2.destroyAllWindows()
        env.close()
        print("\nVisualization completed!")


if __name__ == "__main__":
    import sys
    
    print("Reward Function Test Menu")
    print("1. Test reward components (text output)")
    print("2. Visualize reward breakdown (with video)")
    print("0. Exit")
    
    choice = input("\nEnter choice (0-2): ").strip()
    
    if choice == "1":
        test_reward_components()
    elif choice == "2":
        visualize_reward_breakdown()
    elif choice == "0":
        print("Exiting...")
        sys.exit(0)
    else:
        print("Invalid choice.")

