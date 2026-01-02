1. Project Overview

This project implements a reinforcement learning (RL) based self-driving agent for GTA San Andreas (PC) using screen capture, keyboard control, and PPO (Proximal Policy Optimization).

Since GTA SA has no official API, the environment is built by:

Capturing game frames

Sending keyboard inputs

Using CLEO mods for vehicle repair, flip, and teleport reset

2. System Specifications (Target Setup)

This project is optimized for the following hardware:

CPU: AMD Ryzen 5 4600H

GPU: NVIDIA GeForce GTX (4 GB VRAM)

RAM: 8 GB

OS: Windows 64-bit

3.2 Installed Mods (Your Setup)

The following features are already installed and confirmed:

✅ Automatic vehicle repair when damaged

✅ Automatic vehicle flip when upside down

✅ Teleport to map marker using hotkeys

Y → enter teleport mode

X → teleport to waypoint

4.2 Required Libraries
pip install numpy opencv-python mss pydirectinput
pip install gym==0.26.2
pip install stable-baselines3[extra]
pip install torch torchvision torchaudio


Verify GPU support:

import torch
print(torch.cuda.is_available())

5.2 Action Space (Discrete)

Only 3 actions are used to improve learning stability:

Action ID	Description
0	Go straight (W)
1	Turn left (W + A)
2	Turn right (W + D)

No braking or reverse actions.

5.4 Episode Reset Logic

When an episode ends:

Press Y

Short delay

Press X

Wait for teleport completion

GTA SA
 ├─ Screen Capture (mss + OpenCV)
 ├─ Observation (84×84 grayscale)
 ├─ PPO Agent (CNN policy)
 ├─ Keyboard Control (pydirectinput)
 └─ Reset via CLEO teleport (Y → X)

 Training Parameters (Optimized for 4 GB VRAM)

Learning rate: 2.5e-4

Steps per update: 64

Batch size: 32

Discount factor (γ): 0.99

Device: cuda

9. Project Limitations

No access to true speed or position

Rewards are heuristic-based

Traffic and pedestrians introduce noise

Learning is slower than simulator-based environments

