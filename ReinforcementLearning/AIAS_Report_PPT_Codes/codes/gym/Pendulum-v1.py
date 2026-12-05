# https://gymnasium.farama.org/environments/classic_control/pendulum/

# pip3 install 'gymnasium[all]'
# pip3 install pyglet

# To run
# python3 Pendulum-v1.py

import gymnasium as gym
import numpy as np

env = gym.make("Pendulum-v1", render_mode="human")

# Continuous 3-dimensional observation space

# 0: x-coordinate of the free end of pendulum
# 1: y-coordinate of the free end of pendulum
# 2: angular velocity of pendulum

print(env.observation_space.low)
print(env.observation_space.high)

# Continuous 1-dimensional observation space

# 0: applied torque

print(env.action_space.low[0])
print(env.action_space.high[0])

episodes = 5

for episode in range(1, episodes+1):
  state = env.reset()[0]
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
