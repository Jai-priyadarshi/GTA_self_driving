"""
Test script for GTA San Andreas RL environment.
Tests screen capture, keyboard control, and environment wrapper.
"""

import numpy as np
import cv2
import time
import sys
import atexit
from src import GTAEnvironment, ScreenCapture, KeyboardController, preprocess_frame, select_screen_roi, load_roi_from_json


def cleanup_windows():
    """Cleanup function to close all OpenCV windows."""
    try:
        # Try to close common window names first
        common_windows = [
            'GTA Screen Capture',
            'Environment Observation',
            'Original Frame',
            'Processed Frame (84x84)',
            'ROI Capture',
            'Select ROI - Click and drag, then press SPACE to confirm or ESC to cancel'
        ]
        for win_name in common_windows:
            try:
                cv2.destroyWindow(win_name)
            except:
                pass
        # Then destroy all remaining windows
        cv2.destroyAllWindows()
        # Give it a moment to process
        cv2.waitKey(1)
    except:
        pass


# Register cleanup function to run on exit
atexit.register(cleanup_windows)


def test_screen_capture():
    """Test screen capture functionality."""
    print("\n=== Testing Screen Capture ===")
    print("Make sure GTA San Andreas is running and visible on screen.")
    print("Press 'q' to quit or Ctrl+C to stop.")
    
    # Clean up any existing windows first
    cleanup_windows()
    
    window_name = 'GTA Screen Capture'
    screen_capture = None
    
    try:
        # You can specify a region, or use None for full screen
        # Example: monitor_region = {"top": 0, "left": 0, "width": 1920, "height": 1080}
        screen_capture = ScreenCapture()
        
        # Create named window once before the loop
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        print("\nCapturing frames... (Press 'q' to quit)")
        frame_count = 0
        
        while True:
            frame = screen_capture.capture_frame()
            frame_count += 1
            
            # Update the same window (reusing the named window)
            cv2.imshow(window_name, frame)
            
            # Check for 'q' key press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            if frame_count % 30 == 0:
                print(f"Captured {frame_count} frames")
        
        print("Screen capture test completed!")
        
    except KeyboardInterrupt:
        print("\nScreen capture test interrupted.")
    except Exception as e:
        print(f"Error in screen capture test: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Always cleanup
        if screen_capture:
            screen_capture.close()
        try:
            cv2.destroyWindow(window_name)
        except:
            pass
        cleanup_windows()


def test_keyboard_control():
    """Test keyboard control functionality."""
    print("\n=== Testing Keyboard Control ===")
    print("Make sure GTA San Andreas is running and focused.")
    print("The agent will perform actions. Press Ctrl+C to stop.")
    
    try:
        controller = KeyboardController()
        
        print("\nStarting keyboard test in 7 seconds...")
        time.sleep(7)
        
        print("Testing action 0 (straight)...")
        controller.press_action(0, duration=0.5)
        time.sleep(1)
        
        print("Testing action 1 (left)...")
        controller.press_action(1, duration=0.5)
        time.sleep(1)
        
        print("Testing action 2 (right)...")
        controller.press_action(2, duration=0.5)
        time.sleep(1)
        
        print("Testing reset (teleport)...")
        controller.reset_episode(teleport_delay=0.5, wait_after_teleport=1.0)
        
        print("Keyboard control test completed!")
        
    except KeyboardInterrupt:
        print("\nKeyboard control test interrupted.")
        controller.release_all_keys()
    except Exception as e:
        print(f"Error in keyboard control test: {e}")
        controller.release_all_keys()


def test_environment():
    """Test the full environment wrapper."""
    print("\n=== Testing GTA Environment ===")
    print("Make sure GTA San Andreas is running and focused.")
    print("The environment will run for a few steps. Press Ctrl+C to stop.")
    
    try:
        # Ask if user wants to select ROI
        use_roi = input("\nDo you want to select a ROI for screen capture? (y/n): ").strip().lower()
        monitor_region = None
        
        if use_roi == 'y':
            roi_region = select_screen_roi()
            # Clean up ROI selector window
            cleanup_windows()
            if roi_region:
                monitor_region = roi_region
                print(f"Using ROI: {monitor_region}")
            else:
                print("ROI selection cancelled.")
                # Try to load from JSON file
                monitor_region = load_roi_from_json()
                if monitor_region:
                    print(f"Loaded ROI from roi_config.json: {monitor_region}")
                else:
                    print("No ROI config found, using full screen.")
        else:
            # Try to load from JSON file
            monitor_region = load_roi_from_json()
            if monitor_region:
                print(f"Loaded ROI from roi_config.json: {monitor_region}")
            else:
                print("No ROI config found, using full screen.")
        
        # Clean up any existing windows before creating environment
        cleanup_windows()
        
        # Create environment
        env = GTAEnvironment(
            monitor_region=monitor_region,  # Use selected ROI or full screen
            action_duration=0.1,
            reset_delay=0.5,
            reset_wait=1.0,
            frame_skip=1,
            use_frame_stack=False
        )
        
        print(f"Action space: {env.action_space}")
        print(f"Observation space: {env.observation_space.shape}")
        
        print("\nResetting environment...")
        obs, info = env.reset()
        print(f"Initial observation shape: {obs.shape}")
        print(f"Observation range: [{obs.min():.3f}, {obs.max():.3f}]")
        
        # Clean up any existing windows
        cleanup_windows()
        window_name = 'Environment Observation'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        
        print("\nRunning 10 test steps...")
        for step in range(10):
            # Random action
            action = env.action_space.sample()
            print(f"Step {step + 1}: Action = {action}")
            
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            print(f"  Reward: {reward:.3f}, Terminated: {terminated}, Truncated: {truncated}, Step count: {info['step_count']}")
            
            # Display observation (reusing the same window)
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
            obs_display = (obs_2d * 255).astype(np.uint8)
            cv2.imshow(window_name, obs_display)
            cv2.waitKey(100)  # Wait 100ms
            
            if done:
                print("Episode ended, resetting...")
                obs, info = env.reset()
            
            time.sleep(0.1)
        
        cleanup_windows()
        env.close()
        print("\nEnvironment test completed!")
        
    except KeyboardInterrupt:
        print("\nEnvironment test interrupted.")
    except Exception as e:
        print(f"Error in environment test: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Always cleanup
        try:
            cv2.destroyAllWindows()
        except:
            pass
        try:
            env.close()
        except:
            pass


def test_preprocessing():
    """Test image preprocessing."""
    print("\n=== Testing Image Preprocessing ===")
    
    # Clean up any existing windows first
    cleanup_windows()
    
    screen_capture = None
    
    try:
        screen_capture = ScreenCapture()
        
        print("Capturing a frame...")
        frame = screen_capture.capture_frame()
        print(f"Original frame shape: {frame.shape}")
        
        print("Preprocessing frame...")
        processed = preprocess_frame(frame, target_size=(84, 84))
        print(f"Processed frame shape: {processed.shape}")
        print(f"Processed frame range: [{processed.min():.3f}, {processed.max():.3f}]")
        
        # Create named windows
        win1_name = 'Original Frame'
        win2_name = 'Processed Frame (84x84)'
        cv2.namedWindow(win1_name, cv2.WINDOW_NORMAL)
        cv2.namedWindow(win2_name, cv2.WINDOW_NORMAL)
        
        # Display both
        cv2.imshow(win1_name, frame)
        processed_display = (processed * 255).astype(np.uint8)
        cv2.imshow(win2_name, processed_display)
        
        print("\nPress any key to close...")
        cv2.waitKey(0)
        
        print("Preprocessing test completed!")
        
    except Exception as e:
        print(f"Error in preprocessing test: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Always cleanup
        if screen_capture:
            screen_capture.close()
        try:
            cv2.destroyWindow(win1_name)
            cv2.destroyWindow(win2_name)
        except:
            pass
        cleanup_windows()


def test_roi_selection():
    """Test ROI selection functionality."""
    print("\n=== Testing ROI Selection ===")
    print("This will allow you to visually select a screen region.")
    
    try:
        roi_region = select_screen_roi()
        
        if roi_region:
            print(f"\nSelected ROI:")
            print(f"  Top: {roi_region['top']}")
            print(f"  Left: {roi_region['left']}")
            print(f"  Width: {roi_region['width']}")
            print(f"  Height: {roi_region['height']}")
            
            # Test capturing from selected ROI
            print("\nTesting capture from selected ROI...")
            screen_capture = ScreenCapture(roi_region)
            
            # Clean up any existing windows
            cleanup_windows()
            roi_win_name = 'ROI Capture'
            cv2.namedWindow(roi_win_name, cv2.WINDOW_NORMAL)
            
            print("Capturing 5 frames from ROI...")
            for i in range(5):
                frame = screen_capture.capture_frame()
                cv2.imshow(roi_win_name, frame)
                cv2.waitKey(500)
                print(f"  Frame {i+1} captured: {frame.shape}")
            
            screen_capture.close()
            try:
                cv2.destroyWindow(roi_win_name)
            except:
                pass
            cleanup_windows()
            
            # Save ROI to file for future use
            save = input("\nSave this ROI to a file? (y/n): ").strip().lower()
            if save == 'y':
                filename = input("Enter filename (e.g., roi_config.txt): ").strip()
                if filename:
                    with open(filename, 'w') as f:
                        f.write(f"monitor_region = {roi_region}\n")
                    print(f"ROI saved to {filename}")
            
            print("\nROI selection test completed!")
        else:
            print("ROI selection was cancelled.")
        
    except Exception as e:
        print(f"Error in ROI selection test: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main test menu."""
    # Clean up any existing windows at start
    cleanup_windows()
    
    print("=" * 60)
    print("GTA San Andreas RL Environment - Test Suite")
    print("=" * 60)
    print("\nSelect a test to run:")
    print("1. Test Screen Capture")
    print("2. Test Keyboard Control")
    print("3. Test Image Preprocessing")
    print("4. Test ROI Selection")
    print("5. Test Full Environment")
    print("6. Run All Tests")
    print("0. Exit")
    
    choice = input("\nEnter your choice (0-6): ").strip()
    
    if choice == "1":
        test_screen_capture()
    elif choice == "2":
        test_keyboard_control()
    elif choice == "3":
        test_preprocessing()
    elif choice == "4":
        test_roi_selection()
    elif choice == "5":
        test_environment()
    elif choice == "6":
        print("\nRunning all tests...")
        cleanup_windows()
        test_preprocessing()
        cleanup_windows()
        time.sleep(1)
        test_roi_selection()
        cleanup_windows()
        time.sleep(1)
        test_screen_capture()
        cleanup_windows()
        time.sleep(1)
        test_keyboard_control()
        cleanup_windows()
        time.sleep(1)
        test_environment()
        cleanup_windows()
    elif choice == "0":
        print("Exiting...")
        sys.exit(0)
    else:
        print("Invalid choice. Please run again.")


if __name__ == "__main__":
    main()

