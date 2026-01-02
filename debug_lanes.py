"""
Debug script to visualize lane detection process.
Shows edges, detected lines, and intermediate steps.
"""
import cv2
import numpy as np
from src import GTAEnvironment, select_screen_roi, preprocess_frame, load_roi_from_json
import time

def debug_lane_detection():
    """Debug lane detection with visual output."""
    print("=" * 60)
    print("Lane Detection Debug Tool")
    print("=" * 60)
    
    # Ask if user wants to select ROI
    use_roi = input("\nDo you want to select a ROI for screen capture? (y/n): ").strip().lower()
    monitor_region = None
    
    if use_roi == 'y':
        print("\nSelect ROI on your screen...")
        roi_region = select_screen_roi()
        # Clean up ROI selector window
        cv2.destroyAllWindows()
        if roi_region:
            monitor_region = roi_region
            print(f"\nUsing ROI: top={monitor_region['top']}, left={monitor_region['left']}, "
                  f"width={monitor_region['width']}, height={monitor_region['height']}")
        else:
            print("ROI selection cancelled.")
            # Try to load from JSON file
            monitor_region = load_roi_from_json()
            if monitor_region:
                print(f"Loaded ROI from roi_config.json: top={monitor_region['top']}, left={monitor_region['left']}, "
                      f"width={monitor_region['width']}, height={monitor_region['height']}")
            else:
                print("No ROI config found, using full screen.")
    else:
        # Try to load from JSON file
        monitor_region = load_roi_from_json()
        if monitor_region:
            print(f"\nLoaded ROI from roi_config.json: top={monitor_region['top']}, left={monitor_region['left']}, "
                  f"width={monitor_region['width']}, height={monitor_region['height']}")
        else:
            print("No ROI config found, using full screen.")
    
    print("\nInitializing environment...")
    env = GTAEnvironment(monitor_region=monitor_region)
    
    print("Resetting environment...")
    obs, info = env.reset()
    
    print("\nWaiting 3 seconds for game to stabilize...")
    time.sleep(3)
    
    print("\nStarting live lane detection visualization...")
    print("Press 'q' in any window to quit, 's' to take a single frame snapshot")
    print("NOTE: Keep the OpenCV windows visible and not minimized for best performance")
    
    # Setup windows with proper flags for responsiveness
    cv2.namedWindow("Original Frame", cv2.WINDOW_NORMAL | cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("ROI with Lines", cv2.WINDOW_NORMAL | cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Edges", cv2.WINDOW_NORMAL | cv2.WINDOW_AUTOSIZE)
    # Set window properties
    cv2.resizeWindow("Original Frame", 400, 400)
    cv2.resizeWindow("ROI with Lines", 400, 400)
    cv2.resizeWindow("Edges", 400, 400)
    
    cv2.moveWindow("Original Frame", 100, 100)
    cv2.moveWindow("ROI with Lines", 550, 100)
    cv2.moveWindow("Edges", 1000, 100)
    
    # Enable window to be responsive
    print("Windows created. Make sure they're not minimized.")
    
    frame_count = 0
    running = True
    
    # Option: capture without taking actions (just refresh frame)
    capture_only = input("\nCapture frames without taking actions? (y/n, default=y): ").strip().lower()
    if capture_only != 'n':
        print("Capturing frames only (no actions)...")
        capture_only = True
    else:
        print("Taking random actions (car will move)...")
        capture_only = False
    
    # Option: limit frame processing for testing
    max_frames_input = input("\nLimit number of frames to process? (Enter number or press Enter for unlimited): ").strip()
    max_frames = None
    if max_frames_input:
        try:
            max_frames = int(max_frames_input)
            print(f"Will process up to {max_frames} frames")
        except ValueError:
            print("Invalid input, processing unlimited frames")
            max_frames = None
    
    print("\nStarting capture loop...")
    
    while running:
        try:
            # Get current frame (refresh it)
            if capture_only:
                # Just capture current screen without taking action
                # Force a frame refresh by accessing the screen capture directly
                if hasattr(env, 'screen_capture'):
                    try:
                        frame_rgb = env.screen_capture.capture_frame()
                        if frame_rgb is not None:
                            # Update current_frame manually
                            env.current_frame = preprocess_frame(frame_rgb)
                        else:
                            print(f"[Frame {frame_count}] WARNING: Failed to capture frame")
                            time.sleep(0.1)
                            continue
                    except Exception as e:
                        print(f"[Frame {frame_count}] ERROR capturing frame: {e}")
                        time.sleep(0.1)
                        continue
                else:
                    print(f"[Frame {frame_count}] ERROR: screen_capture not available")
                    break
            else:
                # Take a step to get new frame
                try:
                    if frame_count == 0:
                        if env.current_frame is None:
                            obs, info = env.step(0)  # Take a step to get frame
                    else:
                        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
                        if terminated or truncated:
                            obs, info = env.reset()
                except Exception as e:
                    print(f"[Frame {frame_count}] ERROR in step: {e}")
                    time.sleep(0.1)
                    continue
            
            # Get current frame
            if env.current_frame is None:
                print(f"[Frame {frame_count}] ERROR: No current frame available!")
                time.sleep(0.1)
                continue
            
            frame_uint8 = (env.current_frame * 255).astype(np.uint8)
            height, width = frame_uint8.shape
            
            if frame_count == 0:
                print(f"\n[Frame {frame_count}] Frame Info:")
                print(f"  Shape: {frame_uint8.shape} (HxW)")
                print(f"  Dtype: {frame_uint8.dtype}")
                print(f"  Min/Max: {frame_uint8.min()}/{frame_uint8.max()}")
                print(f"  Mean: {frame_uint8.mean():.2f}")
            
            # Focus on bottom 60% of frame (where road/lanes are)
            roi_top = int(height * 0.5)  # Use bottom 50% (matching gta_env.py)
            roi_bottom = height
            roi = frame_uint8[roi_top:roi_bottom, :]
            roi_height, roi_width = roi.shape
            
            if frame_count == 0:
                print(f"\n[Frame {frame_count}] ROI Info:")
                print(f"  ROI shape: {roi.shape} (from row {roi_top} to {roi_bottom})")
                print(f"  ROI size: {roi_width}x{roi_height} pixels")
            
            # Apply Gaussian blur and edge detection
            blurred = cv2.GaussianBlur(roi, (5, 5), 0)
            
            # Try multiple Canny thresholds
            edges_low = cv2.Canny(blurred, 30, 100)
            edges_med = cv2.Canny(blurred, 50, 150)
            edges_high = cv2.Canny(blurred, 100, 200)
            
            edge_density_low = np.sum(edges_low > 0) / edges_low.size
            edge_density_med = np.sum(edges_med > 0) / edges_med.size
            edge_density_high = np.sum(edges_high > 0) / edges_high.size
            
            if frame_count == 0:
                print(f"\n[Frame {frame_count}] Edge Detection:")
                print(f"  Canny(30, 100): {edge_density_low*100:.2f}% edge pixels ({np.sum(edges_low > 0)}/{edges_low.size} pixels)")
                print(f"  Canny(50, 150): {edge_density_med*100:.2f}% edge pixels ({np.sum(edges_med > 0)}/{edges_med.size} pixels)")
                print(f"  Canny(100, 200): {edge_density_high*100:.2f}% edge pixels ({np.sum(edges_high > 0)}/{edges_high.size} pixels)")
            
            # Choose best edges
            if 0.05 <= edge_density_low <= 0.30:
                edges = edges_low
                selected_canny = "Low (30, 100)"
            elif 0.05 <= edge_density_med <= 0.30:
                edges = edges_med
                selected_canny = "Med (50, 150)"
            elif 0.05 <= edge_density_high <= 0.30:
                edges = edges_high
                selected_canny = "High (100, 200)"
            else:
                edges = edges_med
                selected_canny = "Med (50, 150) [default - no optimal density]"
            
            if frame_count == 0:
                print(f"  Selected: {selected_canny}")
                print(f"  Final edge density: {np.sum(edges > 0) / edges.size * 100:.2f}%")
            
            # Run lane detection
            lane_reward, lane_info = env._detect_lanes()
            
            # Print detailed detection info (less frequently to avoid flooding)
            if frame_count == 0 or frame_count % 30 == 0:  # Print every 30 frames or first frame
                print(f"\n[Frame {frame_count}] Lane Detection Results:")
                print(f"  Lanes detected: {lane_info.get('lanes_detected', False)}")
                print(f"  Hough detected: {lane_info.get('hough_detected', False)}")
                print(f"    Raw Hough lines: {lane_info.get('raw_hough_count', 0)}")
                print(f"    Left lines: {lane_info.get('left_lines_count', 0)}, Right lines: {lane_info.get('right_lines_count', 0)}")
                if lane_info.get('raw_hough_count', 0) > 0:
                    print(f"    Filtered out - Horizontal: {lane_info.get('hough_filtered_horizontal', 0)}, "
                          f"Slope: {lane_info.get('hough_filtered_slope', 0)}, "
                          f"Position: {lane_info.get('hough_filtered_position', 0)}")
                print(f"  Peak detected: {lane_info.get('peak_detected', False)}")
                
                detected_lines = lane_info.get('detected_lines', {})
                left_lines = detected_lines.get('left', [])
                right_lines = detected_lines.get('right', [])
                print(f"  Hough lines - Left: {len(left_lines)}, Right: {len(right_lines)}")
                
                if left_lines:
                    slopes = [line[4] for line in left_lines[:3]]
                    print(f"    Left line slopes: {[f'{s:.2f}' for s in slopes]}")
                if right_lines:
                    slopes = [line[4] for line in right_lines[:3]]
                    print(f"    Right line slopes: {[f'{s:.2f}' for s in slopes]}")
                
                detected_peaks = lane_info.get('detected_peaks', [])
                left_peaks = lane_info.get('left_peaks', [])
                right_peaks = lane_info.get('right_peaks', [])
                print(f"  Peak detection - Total: {len(detected_peaks)}, Left: {len(left_peaks)}, Right: {len(right_peaks)}")
                if detected_peaks:
                    print(f"    Peak positions: {[int(p) for p in detected_peaks]}")
                # Show peak detection stats
                if 'peak_max_val' in lane_info:
                    print(f"    Peak stats - Max: {lane_info['peak_max_val']:.1f}, Mean: {lane_info['peak_mean_val']:.1f}, Threshold: {lane_info['peak_threshold']:.1f}")
                    print(f"    Peaks before/after filtering: {lane_info.get('peak_count_before_filter', 0)} -> {lane_info.get('peak_count_after_filter', 0)}")
                
                print(f"  Left lane X: {lane_info.get('left_lane_x')}")
                print(f"  Right lane X: {lane_info.get('right_lane_x')}")
                print(f"  Lane center: {lane_info.get('lane_center')}")
                print(f"  Car position: {lane_info.get('car_position')}")
                print(f"  Distance from center: {lane_info.get('distance_from_center', 0.0):.4f}")
                print(f"  Lane reward: {lane_info.get('lane_reward', 0.0):.4f}")
                
                if not lane_info.get('lanes_detected', False):
                    print(f"  ⚠️  WARNING: No lanes detected!")
                    if not lane_info.get('hough_detected', False) and not lane_info.get('peak_detected', False):
                        print(f"     - Neither Hough nor Peak detection found lanes")
                    elif not lane_info.get('hough_detected', False):
                        print(f"     - Hough detection failed (no lines found)")
                    elif not lane_info.get('peak_detected', False):
                        print(f"     - Peak detection failed (no peaks found)")
            
            # Create visualization
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
            edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
            frame_rgb = cv2.cvtColor(frame_uint8, cv2.COLOR_GRAY2RGB)
            
            # Draw ROI rectangle on original frame
            cv2.rectangle(frame_rgb, (0, roi_top), (width, roi_bottom), (0, 255, 0), 1)
            
            # Draw ALL Hough lines first (for debugging) - in gray
            if lane_info.get('all_hough_lines'):
                for x1, y1, x2, y2 in lane_info['all_hough_lines']:
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    y1_abs = y1 + roi_top
                    y2_abs = y2 + roi_top
                    cv2.line(roi_rgb, (x1, y1), (x2, y2), (128, 128, 128), 1)  # Gray - all lines
                    cv2.line(frame_rgb, (x1, y1_abs), (x2, y2_abs), (128, 128, 128), 1)
            
            # Draw detected lane lines (filtered)
            if lane_info.get('detected_lines'):
                detected_lines = lane_info['detected_lines']
                
                # Draw left lane lines (blue)
                if 'left' in detected_lines and len(detected_lines['left']) > 0:
                    for line_data in detected_lines['left']:
                        if len(line_data) >= 4:
                            x1, y1, x2, y2 = int(line_data[0]), int(line_data[1]), int(line_data[2]), int(line_data[3])
                            y1_abs = y1 + roi_top
                            y2_abs = y2 + roi_top
                            cv2.line(roi_rgb, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue - thicker
                            cv2.line(frame_rgb, (x1, y1_abs), (x2, y2_abs), (255, 0, 0), 2)
                
                # Draw right lane lines (red)
                if 'right' in detected_lines and len(detected_lines['right']) > 0:
                    for line_data in detected_lines['right']:
                        if len(line_data) >= 4:
                            x1, y1, x2, y2 = int(line_data[0]), int(line_data[1]), int(line_data[2]), int(line_data[3])
                            y1_abs = y1 + roi_top
                            y2_abs = y2 + roi_top
                            cv2.line(roi_rgb, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red - thicker
                            cv2.line(frame_rgb, (x1, y1_abs), (x2, y2_abs), (0, 0, 255), 2)
            
            # Draw lane center and car position
            if lane_info.get('lane_center') is not None:
                lane_center_x = int(lane_info['lane_center'])
                cv2.line(roi_rgb, (lane_center_x, 0), (lane_center_x, roi_height), (0, 255, 0), 2)  # Green
                cv2.line(frame_rgb, (lane_center_x, roi_top), (lane_center_x, height), (0, 255, 0), 2)
            
            if lane_info.get('car_position') is not None:
                car_x = int(lane_info['car_position'])
                cv2.circle(roi_rgb, (car_x, roi_height - 10), 5, (0, 255, 255), -1)  # Yellow
                cv2.circle(frame_rgb, (car_x, height - 10), 5, (0, 255, 255), -1)
            
            # Draw detected peaks (if using peak detection)
            if lane_info.get('detected_peaks'):
                for peak_x in lane_info['detected_peaks']:
                    cv2.circle(roi_rgb, (int(peak_x), roi_height - 5), 3, (255, 255, 0), -1)  # Cyan
            
            # Add text overlay with detection info
            info_text = [
                f"Frame: {frame_count}",
                f"Lanes detected: {lane_info.get('lanes_detected', False)}",
                f"Hough: {lane_info.get('hough_detected', False)}",
                f"Peaks: {lane_info.get('peak_detected', False)}",
            ]
            if lane_info.get('lane_center') is not None:
                info_text.append(f"Lane center: {lane_info['lane_center']:.1f}")
                info_text.append(f"Distance: {lane_info.get('distance_from_center', 0.0):.3f}")
                info_text.append(f"Reward: {lane_info.get('lane_reward', 0.0):.3f}")
            
            y_offset = 20
            for text in info_text:
                cv2.putText(frame_rgb, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(roi_rgb, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                y_offset += 20
            
            # Resize for display (4x for visibility)
            display_size = (width * 4, height * 4)
            roi_display = cv2.resize(roi_rgb, display_size, interpolation=cv2.INTER_NEAREST)
            edges_display = cv2.resize(edges_rgb, display_size, interpolation=cv2.INTER_NEAREST)
            frame_display = cv2.resize(frame_rgb, display_size, interpolation=cv2.INTER_NEAREST)
            
            # Show windows (with error handling)
            try:
                cv2.imshow("Original Frame", frame_display)
                cv2.imshow("ROI with Lines", roi_display)
                cv2.imshow("Edges", edges_display)
                
                # Force window update - this is critical for responsiveness
                cv2.waitKey(1)
            except Exception as e:
                print(f"[Frame {frame_count}] ERROR displaying windows: {e}")
                import traceback
                traceback.print_exc()
                break
            
            frame_count += 1
            
            # Check frame limit
            if max_frames is not None and frame_count >= max_frames:
                print(f"\nReached frame limit ({max_frames}), stopping...")
                running = False
                break
            
            # Check for key press (non-blocking with longer timeout)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nQuitting...")
                running = False
                break
            elif key == ord('s'):
                # Snapshot mode - pause and show detailed info
                print(f"\n=== Frame {frame_count} Snapshot ===")
                print(f"Lanes detected: {lane_info.get('lanes_detected', False)}")
                print(f"Hough detected: {lane_info.get('hough_detected', False)}")
                print(f"Peak detected: {lane_info.get('peak_detected', False)}")
                print(f"Left lane X: {lane_info.get('left_lane_x')}")
                print(f"Right lane X: {lane_info.get('right_lane_x')}")
                print(f"Lane center: {lane_info.get('lane_center')}")
                print(f"Distance from center: {lane_info.get('distance_from_center', 0.0):.4f}")
                print(f"Lane reward: {lane_info.get('lane_reward', 0.0):.4f}")
                print("Press any key to continue...")
                cv2.waitKey(0)
            
            # Small delay to control frame rate and allow GUI to process events
            time.sleep(0.03)  # ~30 FPS - reduced delay for better responsiveness
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user (Ctrl+C)")
            running = False
            break
        except Exception as e:
            print(f"\n[Frame {frame_count}] ERROR in main loop: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(0.5)
            if frame_count > 10:  # If we've processed some frames, break
                print("Breaking due to repeated errors...")
                break
    
    print("\nCleaning up...")
    cv2.destroyAllWindows()
    env.close()
    print(f"\nProcessed {frame_count} frames.")
    print("Done!")

if __name__ == "__main__":
    debug_lane_detection()

