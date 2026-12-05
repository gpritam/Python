# Developed by: Samarendra Kumar Sinha, Nivedita Sharma, Pritam Giri
# Date: 1.06.2025

import os
import sys
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.distributions as distributions

import matplotlib.pyplot as plt
import time

def t(x):
    return torch.from_numpy(x).float()

class Actor(nn.Module):
    def __init__(self, state_dim, n_actions):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, n_actions),
            nn.Softmax(dim=-1)
        )

    def forward(self, X):
        return self.model(X)

class Critic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, X):
        return self.model(X)

if not os.path.exists('cartpole_actor_model.pth'):
    # Train the agent
    start = time.time()
    episodes = 1000 # time of execution: 480 seconds (Episode: 692, Mean reward: 1530.68)
    env = gym.make("CartPole-v1", render_mode=None)

    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    actor = Actor(state_dim, n_actions)
    critic = Critic(state_dim)
    adam_actor = torch.optim.Adam(actor.parameters(), lr=1e-3)
    adam_critic = torch.optim.Adam(critic.parameters(), lr=1e-3)

    memory_log_probs = []
    memory_values = []
    memory_rewards = []
    memory_dones = []

    episode_rewards = []
    mean_rewards_list = []
    best_rewards = -np.inf

    for i in range(episodes):
        done = False
        total_reward = 0
        state = env.reset()[0]
        steps = 0

        while not done:
            probs = actor(t(state))
            dist = torch.distributions.Categorical(probs=probs)
            action = dist.sample()

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            total_reward += reward
            steps += 1

            memory_log_probs.append(dist.log_prob(action))
            memory_values.append(critic(t(state)))
            memory_rewards.append(reward)
            # store the *terminal* flag only: a time-limit truncation must still
            # bootstrap from V(next_state), not be treated as a real terminal state
            memory_dones.append(terminated)

            state = next_state
            
            if done or (steps % 10000 == 0 and steps > 0):
                last_q_val = critic(t(next_state)).detach().data.numpy()
                values = torch.stack(memory_values)
                n_memory = len(memory_rewards)
                q_vals = np.zeros((n_memory, 1))

                for ii in range(n_memory):
                    reward = memory_rewards[n_memory-ii-1]
                    done = memory_dones[n_memory-ii-1]
                    last_q_val = reward + 0.99 * last_q_val * (1.0 - done)
                    q_vals[n_memory-ii-1] = last_q_val

                advantage = torch.Tensor(q_vals) - values

                critic_loss = advantage.pow(2).mean()
                adam_critic.zero_grad()
                critic_loss.backward()
                adam_critic.step()

                actor_loss = (-torch.stack(memory_log_probs)*advantage.detach()).mean()
                adam_actor.zero_grad()
                actor_loss.backward()
                adam_actor.step()
                
                memory_log_probs.clear()
                memory_values.clear()
                memory_rewards.clear()
                memory_dones.clear()
                break

        episode_rewards.append(total_reward)
        mean_rewards = np.mean(episode_rewards[-100:])
        mean_rewards_list.append(mean_rewards)

        plt.plot(mean_rewards_list)
        plt.xlabel('Episode')
        plt.ylabel('Total rewards')
        plt.savefig(f'cartpole_a2c.png')

        filewrite = open('cartpole_a2c.tec', 'w')

        for ii in range(len(mean_rewards_list)):
            filewrite.write(f'{ii}\t{mean_rewards_list[ii]}\n')
        
        filewrite.close()

        print(f"Episode: {i}, Mean reward: {mean_rewards:0.2f}")

        # Checkpoint on the best 100-episode mean (the converged policy), not on a
        # single lucky episode -- the latter can freeze an early, non-robust model.
        if best_rewards < mean_rewards:
            best_rewards = mean_rewards
            torch.save(actor.state_dict(),'cartpole_actor_model.pth')

        # CartPole-v1 is capped at 500 steps (reward +1/step); ~475 is "solved"
        if mean_rewards > 475.0:
            break

    env.close()

    end = time.time()
    print(' ')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print(' ')
else:
    # Test the trained agent for one episode
    env = gym.make('CartPole-v1', render_mode='human')

    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    state = env.reset()[0]
    done = False
    total_reward = 0

    actor = Actor(state_dim, n_actions)
    actor.load_state_dict(torch.load('cartpole_actor_model.pth'))
    actor.eval()

    while not done:
        probs = actor(t(state))
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        state, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated
        total_reward += reward

    print(f"Total reward: {total_reward:0.2f}")

    env.close()
