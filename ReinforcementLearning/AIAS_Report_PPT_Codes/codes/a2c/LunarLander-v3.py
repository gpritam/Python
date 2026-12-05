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

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Dropout(dropout),
            nn.PReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
            nn.PReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        x = self.net(x)
        return x

class ActorCritic(nn.Module):
    def __init__(self, actor, critic):
        super().__init__()
        
        self.actor = actor
        self.critic = critic
        
    def forward(self, state):
        
        action_pred = self.actor(state)
        value_pred = self.critic(state)
        
        return action_pred, value_pred

if not os.path.exists('lunarlander_actor_model.pth'):
    # Train the agent
    start = time.time()
    
    env = gym.make('LunarLander-v3', render_mode=None)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    actor = MLP(state_dim, 128, n_actions)
    critic = MLP(state_dim, 128, 1)
    policy = ActorCritic(actor, critic)

    optimizer = optim.Adam(policy.parameters(), lr = 0.0005)

    episodes = 1500 # time of execution: 1140 seconds (Episode: 904, Mean rewards:   152.8, Total rewards:   273.3)
    episode_rewards = []
    mean_rewards_list = []
    best_rewards = -np.inf

    for i in range(episodes):
        policy.train()
        
        log_prob_actions = []
        values = []
        rewards = []
        done = False
        episode_reward = 0
        state = env.reset()[0]

        while not done:
            state = torch.tensor(state)

            action_pred = actor(state)
            value_pred = critic(state)
                    
            action_prob = F.softmax(action_pred, dim = -1)      
            dist = distributions.Categorical(action_prob)
            action = dist.sample()
            log_prob_action = dist.log_prob(action).unsqueeze(0)
            
            state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            log_prob_actions.append(log_prob_action)
            values.append(value_pred)
            rewards.append(reward)

            episode_reward += reward

            if episode_reward < -500.0:
                break

        log_prob_actions = torch.cat(log_prob_actions)
        values = torch.cat(values).squeeze(-1)
        
        returns = []
        R = 0
        
        for r in reversed(rewards):
            R = r + R * 0.99
            returns.insert(0, R)
        
        returns = torch.tensor(returns)
        returns = (returns - returns.mean())/returns.std()

        advantages = returns - values
        advantages = (advantages - advantages.mean())/advantages.std()
        
        advantages = advantages.detach()
        returns = returns.detach()
        
        policy_loss = - (advantages * log_prob_actions).sum()
        value_loss = F.smooth_l1_loss(returns, values).sum()
        
        optimizer.zero_grad()
        policy_loss.backward()
        value_loss.backward()
        optimizer.step()

        policy_loss = policy_loss.item()
        value_loss = value_loss.item()

        episode_rewards.append(episode_reward)
        mean_rewards = np.mean(episode_rewards[-100:])
        mean_rewards_list.append(mean_rewards)
        
        plt.plot(mean_rewards_list)
        plt.xlabel('Episode')
        plt.ylabel('Total rewards')
        plt.savefig(f'lunarlander_a2c.png')

        filewrite = open('lunarlander_a2c.tec', 'w')

        for ii in range(len(mean_rewards_list)):
            filewrite.write(f'{ii}\t{mean_rewards_list[ii]}\n')
        
        filewrite.close()
        
        print(f'Episode: {i:3}, Mean rewards: {mean_rewards:7.1f}, Total rewards: {episode_reward:7.1f}')
        
        # Checkpoint on the best 100-episode mean (the converged policy), not on a
        # single lucky episode -- the latter can freeze an early, non-robust model.
        if best_rewards < mean_rewards:
            best_rewards = mean_rewards
            torch.save(actor.state_dict(),'lunarlander_actor_model.pth')
        
        if mean_rewards >= 150:
            break

    env.close()

    end = time.time()
    print(' ')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print(' ')
else:
    # Test the trained agent for ten episodes
    env = gym.make('LunarLander-v3', render_mode='human')

    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    actor = MLP(state_dim, 128, n_actions)
    actor.load_state_dict(torch.load('lunarlander_actor_model.pth'))
    actor.eval()

    for episode in range(10):
        state = env.reset()[0]
        terminated = False
        truncated = False

        score = 0

        while not (terminated or truncated):
            state = torch.tensor(state)

            action_pred = actor(state)
            action_prob = F.softmax(action_pred, dim = -1)
            dist = distributions.Categorical(action_prob)
            action = dist.sample()

            new_state, reward, terminated, truncated, _ = env.step(action.item())
            score += reward
            state = new_state

        print(f'Episode: {episode}, Score: {score:0.2f}')

    env.close()
