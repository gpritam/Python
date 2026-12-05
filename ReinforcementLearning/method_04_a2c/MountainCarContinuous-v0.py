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

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        m.bias.data.fill_(0.01)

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
        self.model.apply(init_weights)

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
        self.model.apply(init_weights)

    def forward(self, X):
        return self.model(X)

if not os.path.exists('mountaincar_actor_model.pth'):
    # Train the agent
    start = time.time()
    episodes = 5000
    env = gym.make('MountainCarContinuous-v0', render_mode=None)

    state_dim = env.observation_space.shape[0]
    n_actions = 15
    action_space = np.linspace(env.action_space.low[0], env.action_space.high[0], n_actions)

    actor = Actor(state_dim, n_actions)
    critic = Critic(state_dim)
    adam_actor = torch.optim.Adam(actor.parameters(), lr=2e-3)
    adam_critic = torch.optim.Adam(critic.parameters(), lr=2e-3)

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

            next_state, reward, done, _, _ = env.step(np.array([action_space[int(action.item())]]))

            total_reward += reward
            steps += 1

            memory_log_probs.append(dist.log_prob(action))
            memory_values.append(critic(t(state)))
            memory_rewards.append(reward)
            memory_dones.append(done)

            state = next_state
            
            if done or (steps % 500 == 0 and steps > 0):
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
        plt.savefig(f'mountaincar_a2c.png')

        filewrite = open('mountaincar_a2c.tec', 'w')

        for ii in range(len(mean_rewards_list)):
            filewrite.write(f'{ii}\t{mean_rewards_list[ii]}\n')
        
        filewrite.close()

        print(f"Episode: {i}, Mean reward: {mean_rewards:0.2f}")

        if best_rewards < total_reward:
            best_rewards = total_reward
            torch.save(actor.state_dict(),'mountaincar_actor_model.pth')

        if mean_rewards > 50.0:
            break

    env.close()

    end = time.time()
    print(' ')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print(' ')
else:
    # Test the trained agent for one episode
    env = gym.make('MountainCarContinuous-v0', render_mode='human')

    state_dim = env.observation_space.shape[0]
    n_actions = 15
    action_space = np.linspace(env.action_space.low[0], env.action_space.high[0], n_actions)

    state = env.reset()[0]
    done = False
    total_reward = 0
    max_steps = 2000

    actor = Actor(state_dim, n_actions)
    actor.load_state_dict(torch.load('mountaincar_actor_model.pth'))
    actor.eval()

    while not done:
        env.render()
        probs = actor(t(state))
        dist = torch.distributions.Categorical(probs=probs)
        action = dist.sample()
        state, reward, done, _, _ = env.step(np.array([action_space[int(action.item())]]))
        total_reward += reward
        if total_reward >= max_steps:
            break

    print(f"Total reward: {total_reward:0.2f}")

    env.close()
