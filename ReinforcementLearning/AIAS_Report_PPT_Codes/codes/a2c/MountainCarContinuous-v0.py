# Developed by: Samarendra Kumar Sinha, Nivedita Sharma, Pritam Giri
# Date: 1.06.2025
#
# MountainCarContinuous-v0 solved with TD3 (Twin Delayed DDPG).
#
# This is the classic hard-exploration / deceptive-reward task: the only positive
# reward (+100) comes from reaching the flag, while every action costs -0.1*a^2 per
# step. Two failure modes have to be defeated:
#   1. Exploration: with weak or uncorrelated noise the car never reaches the flag,
#      so the agent learns to "do nothing" to avoid the action penalty. We use
#      Ornstein-Uhlenbeck (temporally correlated) noise, which produces sustained
#      pushes that build momentum and actually reach the goal.
#   2. Value overestimation: plain DDPG overestimates Q, which drives the actor to
#      saturate at constant full force (which never solves the hill). TD3 fixes this
#      with twin critics (take the min), delayed actor updates, and target-policy
#      smoothing.
# The greedy (noise-free) policy is what we evaluate and checkpoint, because the
# training reward is inflated by the exploration noise itself.

import os
import copy
import numpy as np
import gymnasium as gym

import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import time

# ----------------------------- hyper-parameters -----------------------------
GAMMA = 0.99
TAU = 0.005               # soft target-network update rate
LR_ACTOR = 1e-3
LR_CRITIC = 1e-3
BUFFER_SIZE = 100_000
BATCH_SIZE = 128
HIDDEN = 64                # 64x64 is ample for this 2-D-state task (keeps the .pth small)
POLICY_NOISE = 0.2        # target-policy smoothing noise
NOISE_CLIP = 0.5          # clip for the smoothing noise
POLICY_DELAY = 2          # update the actor (and targets) every N critic updates
START_STEPS = 5_000       # initial steps driven by OU noise only (fill the buffer)
OU_THETA = 0.15           # OU mean-reversion
OU_SIGMA_START = 0.6      # initial OU noise scale (strong correlated exploration)
OU_SIGMA_END = 0.2        # final OU noise scale
SIGMA_DECAY_EPISODES = 80 # episodes over which the exploration noise decays
EVAL_EVERY = 5            # evaluate the greedy (noise-free) policy this often
EVAL_EPISODES = 5
SEED = 0


def t(x):
    return torch.as_tensor(x, dtype=torch.float32)


class OUNoise:
    """Ornstein-Uhlenbeck process: temporally correlated exploration noise."""

    def __init__(self, action_dim, theta=OU_THETA, sigma=OU_SIGMA_START):
        self.theta = theta
        self.sigma = sigma
        self.action_dim = action_dim
        self.reset()

    def reset(self):
        self.state = np.zeros(self.action_dim, dtype=np.float32)

    def sample(self):
        self.state += -self.theta * self.state + self.sigma * np.random.randn(self.action_dim)
        return self.state


class Actor(nn.Module):
    """Deterministic policy: state -> action."""

    def __init__(self, state_dim, action_dim, action_high):
        super().__init__()
        self.action_high = action_high
        self.net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, action_dim), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x) * self.action_high


class TwinCritic(nn.Module):
    """Two independent Q(s, a) networks (TD3 takes the min of the two)."""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, 1),
        )

    def forward(self, s, a):
        sa = torch.cat([s, a], dim=-1)
        return self.q1(sa).squeeze(-1), self.q2(sa).squeeze(-1)

    def Q1(self, s, a):
        return self.q1(torch.cat([s, a], dim=-1)).squeeze(-1)


class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros((capacity, action_dim), dtype=np.float32)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)

    def add(self, s, a, r, s2, done):
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (t(self.s[idx]), t(self.a[idx]), t(self.r[idx]),
                t(self.s2[idx]), t(self.done[idx]))


# observation normalisation (position and especially the tiny velocity feature)
OBS_LOW = np.array([-1.2, -0.07], dtype=np.float32)
OBS_HIGH = np.array([0.6, 0.07], dtype=np.float32)
OBS_MID = (OBS_HIGH + OBS_LOW) / 2.0
OBS_HALF = (OBS_HIGH - OBS_LOW) / 2.0


def normalize_obs(state):
    return (state - OBS_MID) / OBS_HALF


def evaluate(actor, eval_env, n_episodes=EVAL_EPISODES):
    """Average return of the greedy (noise-free) policy over fixed start states."""
    returns = []
    for k in range(n_episodes):
        state, _ = eval_env.reset(seed=10_000 + k)
        state = normalize_obs(state)
        done = False
        total = 0.0
        while not done:
            with torch.no_grad():
                action = actor(t(state)).numpy()
            next_state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            state = normalize_obs(next_state)
            total += reward
        returns.append(total)
    return float(np.mean(returns))


if not os.path.exists('mountaincar_actor_model.pth'):
    # ------------------------------------------------------------------ TRAIN
    start = time.time()
    episodes = 300
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    env = gym.make('MountainCarContinuous-v0', render_mode=None)
    eval_env = gym.make('MountainCarContinuous-v0', render_mode=None)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_low = float(env.action_space.low[0])
    action_high = float(env.action_space.high[0])

    actor = Actor(state_dim, action_dim, action_high)
    critic = TwinCritic(state_dim, action_dim)
    actor_target = copy.deepcopy(actor)
    critic_target = copy.deepcopy(critic)
    for p in actor_target.parameters():
        p.requires_grad_(False)
    for p in critic_target.parameters():
        p.requires_grad_(False)

    adam_actor = torch.optim.Adam(actor.parameters(), lr=LR_ACTOR)
    adam_critic = torch.optim.Adam(critic.parameters(), lr=LR_CRITIC)

    buffer = ReplayBuffer(BUFFER_SIZE, state_dim, action_dim)
    noise = OUNoise(action_dim)

    eval_rewards_list = []
    best_eval = -np.inf
    total_steps = 0
    update_count = 0

    for i in range(episodes):
        # decay the exploration noise so the deterministic actor must take over
        frac = min(1.0, i / SIGMA_DECAY_EPISODES)
        noise.sigma = OU_SIGMA_START + frac * (OU_SIGMA_END - OU_SIGMA_START)

        state, _ = env.reset(seed=SEED + i)
        state = normalize_obs(state)
        noise.reset()
        done = False
        total_reward = 0.0

        while not done:
            # ---- choose action ----
            if total_steps < START_STEPS:
                action = noise.sample()                       # pure correlated exploration
            else:
                with torch.no_grad():
                    action = actor(t(state)).numpy()
                action = action + noise.sample()
            action = np.clip(action, action_low, action_high)

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_steps += 1

            next_state_n = normalize_obs(next_state)
            # store with the *terminal* flag only (truncation must keep bootstrapping)
            buffer.add(state, action, reward, next_state_n, float(terminated))

            state = next_state_n
            total_reward += reward

            # ---- learn (TD3) ----
            if buffer.size >= BATCH_SIZE:
                s, a, r, s2, d = buffer.sample(BATCH_SIZE)
                update_count += 1

                with torch.no_grad():
                    # target-policy smoothing: noisy target action, clipped
                    smooth = (torch.randn_like(a) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
                    a2 = (actor_target(s2) + smooth).clamp(action_low, action_high)
                    q1_t, q2_t = critic_target(s2, a2)
                    q_next = torch.min(q1_t, q2_t)            # twin -> reduce overestimation
                    q_target = r + GAMMA * (1.0 - d) * q_next

                q1, q2 = critic(s, a)
                critic_loss = ((q1 - q_target) ** 2).mean() + ((q2 - q_target) ** 2).mean()
                adam_critic.zero_grad()
                critic_loss.backward()
                adam_critic.step()

                # delayed actor + target updates
                if update_count % POLICY_DELAY == 0:
                    actor_loss = -critic.Q1(s, actor(s)).mean()
                    adam_actor.zero_grad()
                    actor_loss.backward()
                    adam_actor.step()

                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), actor_target.parameters()):
                            tp.mul_(1 - TAU).add_(TAU * p)
                        for p, tp in zip(critic.parameters(), critic_target.parameters()):
                            tp.mul_(1 - TAU).add_(TAU * p)

        # ---- periodically evaluate the GREEDY (noise-free) policy ----
        if i % EVAL_EVERY == 0:
            eval_mean = evaluate(actor, eval_env)
            eval_rewards_list.append((i, eval_mean))
            print(f"Episode: {i}, Train reward: {total_reward:0.2f}, "
                  f"Greedy eval: {eval_mean:0.2f}, sigma: {noise.sigma:0.2f}")

            if eval_mean > best_eval:
                best_eval = eval_mean
                torch.save(actor.state_dict(), 'mountaincar_actor_model.pth')

            plt.figure()
            plt.plot([e for e, _ in eval_rewards_list], [v for _, v in eval_rewards_list])
            plt.xlabel('Episode')
            plt.ylabel('Greedy eval reward')
            plt.savefig('mountaincar_a2c.png')
            plt.close()
            with open('mountaincar_a2c.tec', 'w') as filewrite:
                for e, v in eval_rewards_list:
                    filewrite.write(f'{e}\t{v}\n')

            # MountainCarContinuous is considered solved at an average reward of 90
            if eval_mean > 90.0 and i >= 10:
                print("Environment solved.")
                break

    env.close()
    eval_env.close()
    end = time.time()
    print()
    print(f'Best greedy-eval reward: {best_eval:0.2f}')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print()

else:
    # ------------------------------------------------------------------- TEST
    env = gym.make('MountainCarContinuous-v0', render_mode='human')

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    actor = Actor(state_dim, action_dim, float(env.action_space.high[0]))
    actor.load_state_dict(torch.load('mountaincar_actor_model.pth'))
    actor.eval()

    state, _ = env.reset()
    state = normalize_obs(state)
    done = False
    total_reward = 0.0

    while not done:
        with torch.no_grad():
            action = actor(t(state)).numpy()        # deterministic, no exploration noise
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = normalize_obs(next_state)
        total_reward += reward

    print(f"Total reward: {total_reward:0.2f}")
    env.close()
