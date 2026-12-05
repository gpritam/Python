# Developed by: Samarendra Kumar Sinha, Nivedita Sharma, Pritam Giri
# Date: 1.06.2025

import os
import sys
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time

def run(episodes, is_training=True, render=False):
    start = time.time()

    env = gym.make('CartPole-v1', render_mode='human' if render else None)

    alpha = 0.10 # learning rate
    gamma = 0.99 # discount factor

    epsilon = 1.0
    epsilon_decay_rate = 0.00001

    pos_space = np.linspace(-2.4, 2.4, 10)
    vel_space = np.linspace(-4, 4, 10)
    ang_space = np.linspace(-0.2095, 0.2095, 10)
    ang_vel_space = np.linspace(-4, 4, 10)

    if is_training:
        q = np.zeros((len(pos_space)+1, len(vel_space)+1, len(ang_space)+1, len(ang_vel_space)+1, env.action_space.n))
    else:
        f = open('cartpole.pkl', 'rb')
        q = pickle.load(f)
        f.close()

    best_mean_score = -1E6

    score_list = []
    
    for i in range(episodes):
        state = env.reset()[0]
        
        state_p = np.digitize(state[0], pos_space)
        state_v = np.digitize(state[1], vel_space)
        state_a = np.digitize(state[2], ang_space)
        state_av = np.digitize(state[3], ang_vel_space)

        terminated = False
        truncated = False

        steps = 0
        score = 0

        while (not terminated and not truncated and steps < 10000):

            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[state_p, state_v, state_a, state_av, :])

            new_state, reward, terminated, truncated, info = env.step(action)

            new_state_p = np.digitize(new_state[0], pos_space)
            new_state_v = np.digitize(new_state[1], vel_space)
            new_state_a = np.digitize(new_state[2], ang_space)
            new_state_av= np.digitize(new_state[3], ang_vel_space)

            if is_training:
                q_n = q[state_p, state_v, state_a, state_av, action]
                q_n += alpha*(reward + gamma*np.max(q[new_state_p, new_state_v, new_state_a, new_state_av,:]) - q_n)
                q[state_p, state_v, state_a, state_av, action] = q_n

            state = new_state
            
            state_p = new_state_p
            state_v = new_state_v
            state_a = new_state_a
            state_av= new_state_av

            score += reward

            steps += 1

        score_list.append(score)

        if is_training:
            if i != 0 and i % 1000 == 0:
                mean_score = np.mean(score_list[i-1000:i])
                
                # save q table
                if mean_score > best_mean_score:
                    best_mean_score = mean_score
                    
                    f = open('cartpole.pkl','wb')
                    pickle.dump(q, f)
                    f.close()
                
                print(f'Episode: {i}, Epsilon: {epsilon:0.2f}, Mean score: {mean_score:0.1f}')
                
                # save mean_score_list vs episode number
                mean_score_list = []
                
                for j in range(1000,i+1):
                    mean_score_list.append(np.mean(score_list[j-1000:j]))
                
                plt.plot(mean_score_list)
                plt.xlabel('Episode')
                plt.ylabel('Total rewards')
                plt.savefig(f'cartpole_ql.png')
                
                filewrite = open('cartpole_ql.tec', 'w')

                for ii in range(len(mean_score_list)):
                    filewrite.write(f'{ii}\t{mean_score_list[ii]}\n')
        
                filewrite.close()
                
                if mean_score > 1000.0:
                    break
        else:
            print(f'Episode: {i} Score: {score:0.1f}')

        epsilon = max(epsilon - epsilon_decay_rate, 0.05)

    env.close()

    end = time.time()
    print(' ')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print(' ')

if __name__ == '__main__':
    if not os.path.exists('cartpole.pkl'):
        run(50000) # time of execution: 193 seconds
    else:
        run(1, is_training=False, render=True)
