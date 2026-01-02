"""
Training script for GTA San Andreas RL agent using PPO.
"""

import os
import time
import json
from datetime import datetime
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from src import GTAEnvironment, TrainingVisualizerCallback
from config import ENV_CONFIG, REWARD_CONFIG, PPO_CONFIG, TRAINING_CONFIG


def make_env():
    """Create and wrap the GTA environment."""
    # Separate lane detection config from reward config
    lane_config = {
        'lane_detection_enabled': REWARD_CONFIG.get('lane_detection_enabled', True),
        'lane_hough_threshold': REWARD_CONFIG.get('lane_hough_threshold', 50),
        'lane_min_line_length': REWARD_CONFIG.get('lane_min_line_length', 30),
        'lane_max_line_gap': REWARD_CONFIG.get('lane_max_line_gap', 10),
        'lane_reward_decay': REWARD_CONFIG.get('lane_reward_decay', 3.0),
    }
    
    # Create reward config without lane detection params (they're set separately)
    reward_config = {k: v for k, v in REWARD_CONFIG.items() 
                     if not k.startswith('lane_')}
    
    env = GTAEnvironment(
        monitor_region=ENV_CONFIG['monitor_region'],
        action_duration=ENV_CONFIG['action_duration'],
        reset_delay=ENV_CONFIG['reset_delay'],
        reset_wait=ENV_CONFIG['reset_wait'],
        frame_skip=ENV_CONFIG['frame_skip'],
        use_frame_stack=ENV_CONFIG['use_frame_stack'],
        frame_stack_size=ENV_CONFIG['frame_stack_size'],
        max_steps=ENV_CONFIG['max_steps'],
        log_reward_components=ENV_CONFIG['log_reward_components'],
        **reward_config,
        **lane_config  # Add lane detection params
    )
    
    # Wrap with Monitor for statistics
    env = Monitor(env, filename=None, allow_early_resets=True)
    
    return env


def create_callbacks(enable_viz=False):
    """Create training callbacks."""
    callbacks = []
    
    # Training visualization callback
    if enable_viz:
        viz_callback = TrainingVisualizerCallback(
            update_freq=10,  # Update every 10 steps
            window_size=(672, 672),
            position='top-right',
            verbose=1
        )
        callbacks.append(viz_callback)
        print("Live visualization will be shown during training.")
    
    # Checkpoint callback - save model periodically
    checkpoint_callback = CheckpointCallback(
        save_freq=TRAINING_CONFIG['save_freq'],
        save_path=TRAINING_CONFIG['model_save_path'],
        name_prefix='gta_ppo',
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    callbacks.append(checkpoint_callback)
    
    # Evaluation callback - evaluate and save best model
    eval_env = DummyVecEnv([make_env])
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=TRAINING_CONFIG['best_model_save_path'],
        log_path='./logs/eval',
        eval_freq=TRAINING_CONFIG['eval_freq'],
        deterministic=True,
        render=False,
        n_eval_episodes=TRAINING_CONFIG['eval_episodes'],
    )
    callbacks.append(eval_callback)
    
    return CallbackList(callbacks)


def main():
    """Main training function."""
    print("=" * 60)
    print("GTA San Andreas RL Training")
    print("=" * 60)
    
    # Check GPU availability
    if PPO_CONFIG['device'] == 'cuda':
        if torch.cuda.is_available():
            print(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠ GPU not available, switching to CPU")
            PPO_CONFIG['device'] = 'cpu'
    
    # Create directories
    os.makedirs(TRAINING_CONFIG['model_save_path'], exist_ok=True)
    os.makedirs(TRAINING_CONFIG['best_model_save_path'], exist_ok=True)
    os.makedirs(PPO_CONFIG['tensorboard_log'], exist_ok=True)
    
    # Ask for ROI selection
    use_roi = input("\nDo you want to select a ROI for screen capture? (y/n): ").strip().lower()
    if use_roi == 'y':
        from src import select_screen_roi, load_roi_from_json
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
        from src import load_roi_from_json
        roi_region = load_roi_from_json()
        if roi_region:
            ENV_CONFIG['monitor_region'] = roi_region
            print(f"Loaded ROI from roi_config.json: {roi_region}")
        else:
            print("No ROI config found, using full screen.")
    
    # Ask about visualization and enable reward logging if needed
    enable_viz = input("\nEnable live training visualization? (y/n): ").strip().lower() == 'y'
    if enable_viz:
        ENV_CONFIG['log_reward_components'] = True
        print("Reward component logging enabled for visualization.")
    
    # Create environment (after config is set)
    print("\nCreating environment...")
    env = DummyVecEnv([make_env])
    
    # Check if loading existing model
    load_model = input("\nLoad existing model? (y/n): ").strip().lower()
    model = None
    
    if load_model == 'y':
        model_path = input("Enter model path (or press Enter for best_model): ").strip()
        if not model_path:
            model_path = os.path.join(TRAINING_CONFIG['best_model_save_path'], 'best_model.zip')
        
        if os.path.exists(model_path):
            print(f"Loading model from {model_path}...")
            model = PPO.load(model_path, env=env, device=PPO_CONFIG['device'])
            print("Model loaded successfully!")
        else:
            print(f"Model not found at {model_path}, creating new model...")
            model = None
    
    # Create new model if not loaded
    if model is None:
        print("\nCreating new PPO model...")
        print(f"Policy: {PPO_CONFIG['policy']}")
        print(f"Learning rate: {PPO_CONFIG['learning_rate']}")
        print(f"Steps per update: {PPO_CONFIG['n_steps']}")
        print(f"Batch size: {PPO_CONFIG['batch_size']}")
        print(f"Device: {PPO_CONFIG['device']}")
        
        model = PPO(
            policy=PPO_CONFIG['policy'],
            env=env,
            learning_rate=PPO_CONFIG['learning_rate'],
            n_steps=PPO_CONFIG['n_steps'],
            batch_size=PPO_CONFIG['batch_size'],
            n_epochs=PPO_CONFIG['n_epochs'],
            gamma=PPO_CONFIG['gamma'],
            gae_lambda=PPO_CONFIG['gae_lambda'],
            clip_range=PPO_CONFIG['clip_range'],
            ent_coef=PPO_CONFIG['ent_coef'],
            vf_coef=PPO_CONFIG['vf_coef'],
            max_grad_norm=PPO_CONFIG['max_grad_norm'],
            verbose=PPO_CONFIG['verbose'],
            device=PPO_CONFIG['device'],
            tensorboard_log=PPO_CONFIG['tensorboard_log'],
            policy_kwargs={'normalize_images': False},  # Images are already normalized [0, 1]
        )
    
    # Create callbacks (visualization already asked above)
    callbacks = create_callbacks(enable_viz=enable_viz)
    
    # Save training configuration
    config_save = {
        'env_config': ENV_CONFIG,
        'reward_config': REWARD_CONFIG,
        'ppo_config': PPO_CONFIG,
        'training_config': TRAINING_CONFIG,
        'timestamp': datetime.now().isoformat(),
    }
    
    config_path = os.path.join(TRAINING_CONFIG['model_save_path'], 'training_config.json')
    with open(config_path, 'w') as f:
        json.dump(config_save, f, indent=4)
    print(f"\nTraining configuration saved to {config_path}")
    
    # Training countdown
    print("\n" + "=" * 60)
    print("Starting training in 10 seconds...")
    print("Make sure GTA San Andreas is running and focused!")
    print("=" * 60)
    
    for i in range(10, 0, -1):
        print(f"Starting in {i} seconds...", end='\r')
        time.sleep(1)
    print("\n")
    
    # Start training
    print(f"Training for {TRAINING_CONFIG['total_timesteps']:,} timesteps...")
    print(f"Model will be saved every {TRAINING_CONFIG['save_freq']:,} steps")
    print(f"Evaluation every {TRAINING_CONFIG['eval_freq']:,} steps")
    print(f"Tensorboard logs: {PPO_CONFIG['tensorboard_log']}")
    print("\nPress Ctrl+C to stop training (model will be saved)\n")
    
    try:
        model.learn(
            total_timesteps=TRAINING_CONFIG['total_timesteps'],
            callback=callbacks,
            log_interval=TRAINING_CONFIG['log_interval'],
            tb_log_name="PPO_GTA",
            progress_bar=True,
        )
        
        # Save final model
        final_model_path = os.path.join(TRAINING_CONFIG['model_save_path'], 'final_model.zip')
        model.save(final_model_path)
        print(f"\n✓ Training completed! Final model saved to {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        
        # Save current model
        interrupted_model_path = os.path.join(TRAINING_CONFIG['model_save_path'], 'interrupted_model.zip')
        model.save(interrupted_model_path)
        print(f"Current model saved to {interrupted_model_path}")
        
    finally:
        env.close()
        print("\nTraining session ended.")


if __name__ == "__main__":
    main()

