# https://gymnasium.farama.org/environments/classic_control/mountain_car_continuous/

# pip3 install 'gymnasium[all]'
# pip3 install pyglet

# To run
# python3 MountainCarContinuous-v0.py

import random
import gymnasium as gym
import numpy as np

env = gym.make("MountainCarContinuous-v0", render_mode="human")

# Continuous 2-dimensional observation space

# 0: position of the car along the x-axis
# 1: velocity of the car along the x-axis

print(env.observation_space.low)
print(env.observation_space.high)

# Continuous 1-dimensional action space

# 0: force applied on the car

print(env.action_space.low)
print(env.action_space.high)

state = env.reset()
terminated = False
truncated = False
score = 0

while (not terminated and not truncated and score > -10.0):
  action = env.action_space.sample()
  new_state, reward, terminated, truncated, info = env.step(action)
  score += reward
  state = new_state
  env.render()
  print(f'Score: {score}')

env.close()
