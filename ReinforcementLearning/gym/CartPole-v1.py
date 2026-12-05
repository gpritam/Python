# https://gymnasium.farama.org/environments/classic_control/cart_pole/

# pip3 install 'gymnasium[all]'
# pip3 install pyglet

# To run
# python3 CartPole-v1.py

import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1", render_mode="human")

# Continuous 4-dimensional observation space

# 0: cart position
# 1: cart velocity
# 2: pole angle
# 3: pole angular velocity

print(env.observation_space.low)
print(env.observation_space.high)

# Discrete action space with 2 possible actions

# 0: Push cart to the left
# 1: Push cart to the right

print(env.action_space.n)

episodes = 10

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
