# https://gymnasium.farama.org/environments/box2d/lunar_lander/

# pip3 install 'gymnasium[all]'
# pip3 install pyglet

# To run
# python3 LunarLander-v3.py

import random
import gymnasium as gym
import numpy as np

env = gym.make("LunarLander-v3", render_mode="human")

# Continuous 8-dimensional observation space

# 0: x-coordinate of the lander
# 1: y-coordinate of the lander
# 2: linear velocity of the lander in the x-direction
# 3: linear velocity of the lander in the y-direction
# 4: angle of the lander w.r.t. the x-axis
# 5: angular velocity of the lander w.r.t. the z-axis
# 6: left leg is in contact with the ground or not
# 7: right leg is in contact with the ground or not

print(env.observation_space.low)
print(env.observation_space.high)

# Discrete action space with 4 possible actions

# 0: do nothing
# 1: fire left orientation engine
# 2: fire main engine
# 3: fire right orientation engine

print(env.action_space.n)

episodes = 10

for episode in range(episodes):
  state = env.reset()
  terminated = False
  truncated = False
  score = 0

  while (not terminated and not truncated):
    action = env.action_space.sample()
    new_state, reward, terminated, truncated, info = env.step(action)
    score += reward
    state = new_state
    env.render()
	
  print(f'Episode: {episode}, Score: {score}')

env.close()
