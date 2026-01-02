"""
Configuration file for GTA San Andreas RL training.
Contains hyperparameters and training settings.
"""

# Environment Configuration
ENV_CONFIG = {
    'monitor_region': None,  # None = full screen, or use ROI dict
    'action_duration': 0.1,
    'reset_delay': 0.5,
    'reset_wait': 1.0,
    'frame_skip': 1,
    'use_frame_stack': False,
    'frame_stack_size': 4,
    'max_steps': 1000,
    'log_reward_components': False,  # Set to True for detailed logging
}

# Reward Function Configuration
REWARD_CONFIG = {
    'motion_threshold': 0.015,
    'motion_reward': 0.05,
    'motion_penalty': -0.1,
    'alignment_weight': 0.1,
    'smoothness_reward': 0.02,
    'smoothness_penalty': -0.02,
    'crash_motion_threshold': 0.25,
    'crash_penalty': -1.0,
    'stuck_motion_threshold': 0.01,
    'stuck_penalty': -0.5,
    'motion_history_size': 10,
    # Lane Detection Configuration
    'lane_detection_enabled': False,  # Disabled - using edge-based alignment instead
    'lane_hough_threshold': 3,        # Extremely low threshold for 84x84 images (was 5)
    'lane_min_line_length': 3,        # Very short lines for small resolution (was 5)
    'lane_max_line_gap': 25,          # Very large gap tolerance (was 20)
    'lane_reward_decay': 3.0,  # Higher = steeper reward curve
}

# PPO Training Configuration (Optimized for 4GB VRAM)
PPO_CONFIG = {
    'policy': 'CnnPolicy',  # CNN policy for image observations
    'learning_rate': 2.5e-4,
    'n_steps': 64,  # Steps per update
    'batch_size': 32,
    'n_epochs': 10,  # Number of optimization epochs per update
    'gamma': 0.99,  # Discount factor
    'gae_lambda': 0.95,  # GAE lambda parameter
    'clip_range': 0.2,  # PPO clip range
    'ent_coef': 0.01,  # Entropy coefficient (encourages exploration)
    'vf_coef': 0.5,  # Value function coefficient
    'max_grad_norm': 0.5,  # Gradient clipping
    'verbose': 1,
    'device': 'cuda',  # 'cuda' or 'cpu'
    'tensorboard_log': './logs/tensorboard',
}

# Training Configuration
TRAINING_CONFIG = {
    'total_timesteps': 1_000_000,  # Total training steps
    'save_freq': 50_000,  # Save model every N steps
    'eval_freq': 25_000,  # Evaluate every N steps
    'eval_episodes': 5,  # Number of episodes for evaluation
    'model_save_path': './models',
    'best_model_save_path': './models/best_model',
    'log_interval': 10,  # Log every N updates
}

# Evaluation Configuration
EVAL_CONFIG = {
    'deterministic': True,  # Use deterministic actions for evaluation
    'render': False,  # Render during evaluation
    'n_eval_episodes': 10,
}

# Visualization Configuration
VIZ_CONFIG = {
    'enabled': True,
    'update_freq': 10,  # Update every N steps
    'window_size': (672, 672),
    'position': 'top-right',  # 'top-right', 'top-left', 'bottom-right', 'bottom-left'
}

