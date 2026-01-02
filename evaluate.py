"""
Evaluation script for trained GTA San Andreas RL models.
Tests the agent and visualizes its behavior.
"""

import os
import argparse
import numpy as np
import cv2
import time
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from src import GTAEnvironment, select_screen_roi
from config import ENV_CONFIG, REWARD_CONFIG, EVAL_CONFIG


def make_env():
    """Create and wrap the GTA environment."""
    env = GTAEnvironment(
        monitor_region=ENV_CONFIG['monitor_region'],
        action_duration=ENV_CONFIG['action_duration'],
        reset_delay=ENV_CONFIG['reset_delay'],
        reset_wait=ENV_CONFIG['reset_wait'],
        frame_skip=ENV_CONFIG['frame_skip'],
        use_frame_stack=ENV_CONFIG['use_frame_stack'],
        frame_stack_size=ENV_CONFIG['frame_stack_size'],
        max_steps=ENV_CONFIG['max_steps'],
        log_reward_components=True,  # Enable logging for evaluation
        **REWARD_CONFIG
    )
    return env


def evaluate_model(model_path, n_episodes=10, render=False, save_video=False):
    """Evaluate a trained model."""
    print("=" * 60)
    print("GTA San Andreas RL Model Evaluation")
    print("=" * 60)
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    env = DummyVecEnv([make_env])
    model = PPO.load(model_path, env=env, device=device)
    print("Model loaded successfully!")
    
    # Evaluation statistics
    episode_rewards = []
    episode_lengths = []
    episode_info = []
    
    print(f"\nEvaluating for {n_episodes} episodes...")
    print("Make sure GTA San Andreas is running and focused!")
    print("Starting in 5 seconds...\n")
    
    time.sleep(5)
    
    # Clean up windows
    cv2.destroyAllWindows()
    
    # Create visualization window if rendering
    if render:
        window_name = 'Agent Evaluation'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 672, 672)
        
        # Position in top-right
        screen_width = 1920
        try:
            import mss
            with mss.mss() as sct:
                screen_width = sct.monitors[1]['width']
        except:
            pass
        
        cv2.moveWindow(window_name, screen_width - 692, 20)
    
    for episode in range(n_episodes):
        print(f"\nEpisode {episode + 1}/{n_episodes}")
        print("-" * 60)
        
        obs, info = env.reset()
        done = False
        episode_reward = 0.0
        episode_length = 0
        episode_data = {
            'rewards': [],
            'actions': [],
            'motions': [],
            'alignments': [],
        }
        
        while not done:
            # Get action from model
            action, _states = model.predict(obs, deterministic=EVAL_CONFIG['deterministic'])
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            episode_reward += reward[0]
            episode_length += 1
            
            # Store data
            episode_data['rewards'].append(reward[0])
            episode_data['actions'].append(action[0])
            
            if 'motion' in info[0]:
                episode_data['motions'].append(info[0]['motion'])
            if 'alignment' in info[0]:
                episode_data['alignments'].append(info[0]['alignment'])
            
            # Render if enabled
            if render:
                frame = obs[0]
                frame_display = (frame * 255).astype(np.uint8)
                frame_rgb = cv2.cvtColor(frame_display, cv2.COLOR_GRAY2RGB)
                
                # Resize for display
                frame_large = cv2.resize(frame_rgb, (336, 336), interpolation=cv2.INTER_NEAREST)
                
                # Add info overlay
                y_offset = 20
                cv2.putText(frame_large, f"Episode: {episode + 1}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Step: {episode_length}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Action: {action[0]}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Reward: {reward[0]:.4f}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
                y_offset += 25
                cv2.putText(frame_large, f"Total: {episode_reward:.2f}", (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                cv2.imshow(window_name, frame_large)
                cv2.waitKey(10)
            
            if done[0]:
                break
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_info.append(episode_data)
        
        print(f"  Episode reward: {episode_reward:.2f}")
        print(f"  Episode length: {episode_length} steps")
        print(f"  Average reward per step: {episode_reward/episode_length:.4f}")
        
        if episode_data['motions']:
            avg_motion = np.mean(episode_data['motions'])
            print(f"  Average motion: {avg_motion:.4f}")
        if episode_data['alignments']:
            avg_alignment = np.mean(episode_data['alignments'])
            print(f"  Average alignment: {avg_alignment:.3f}")
    
    # Print summary statistics
    print("\n" + "=" * 60)
    print("Evaluation Summary")
    print("=" * 60)
    print(f"Episodes: {n_episodes}")
    print(f"Mean reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Best episode reward: {np.max(episode_rewards):.2f}")
    print(f"Worst episode reward: {np.min(episode_rewards):.2f}")
    
    if render:
        print("\nPress any key to close visualization window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    env.close()
    print("\nEvaluation completed!")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate trained GTA RL model')
    parser.add_argument('--model', type=str, default='./models/best_model/best_model.zip',
                       help='Path to model file')
    parser.add_argument('--episodes', type=int, default=EVAL_CONFIG['n_eval_episodes'],
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render evaluation')
    parser.add_argument('--no-render', dest='render', action='store_false',
                       help='Do not render evaluation')
    parser.set_defaults(render=EVAL_CONFIG['render'])
    
    args = parser.parse_args()
    
    # Check if ROI needs to be selected
    if ENV_CONFIG['monitor_region'] is None:
        from src import load_roi_from_json
        use_roi = input("Do you want to select a ROI for screen capture? (y/n): ").strip().lower()
        if use_roi == 'y':
            roi_region = select_screen_roi()
            if roi_region:
                ENV_CONFIG['monitor_region'] = roi_region
                print(f"Using ROI: {roi_region}")
            else:
                print("ROI selection cancelled.")
                # Try to load from JSON file
                roi_region = load_roi_from_json()
                if roi_region:
                    ENV_CONFIG['monitor_region'] = roi_region
                    print(f"Loaded ROI from roi_config.json: {roi_region}")
                else:
                    print("No ROI config found, using full screen.")
        else:
            # Try to load from JSON file
            roi_region = load_roi_from_json()
            if roi_region:
                ENV_CONFIG['monitor_region'] = roi_region
                print(f"Loaded ROI from roi_config.json: {roi_region}")
            else:
                print("No ROI config found, using full screen.")
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        print("Available models:")
        model_dir = './models'
        if os.path.exists(model_dir):
            for root, dirs, files in os.walk(model_dir):
                for file in files:
                    if file.endswith('.zip'):
                        print(f"  {os.path.join(root, file)}")
        return
    
    evaluate_model(args.model, n_episodes=args.episodes, render=args.render)


if __name__ == "__main__":
    main()

