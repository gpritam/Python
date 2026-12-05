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
    
    env = gym.make('Pendulum-v1', render_mode='human' if render else None)
    
    alpha = 0.1 # learning rate
    gamma = 0.9 # discount factor
	
    epsilon = 1.0
    epsilon_decay_rate = 0.0005

    x  = np.linspace(env.observation_space.low[0], env.observation_space.high[0], 15)
    y  = np.linspace(env.observation_space.low[1], env.observation_space.high[1], 15)
    w  = np.linspace(env.observation_space.low[2], env.observation_space.high[2], 15)

    a = np.linspace(env.action_space.low[0], env.action_space.high[0], 15)

    if is_training:
        q = np.zeros((len(x)+1, len(y)+1, len(w)+1, len(a)+1))
    else:
        f = open('pendulum.pkl', 'rb')
        q = pickle.load(f)
        f.close()
    
    best_mean_score = -1E6

    score_list = []

    for i in range(episodes):
        state = env.reset()[0]
		
        s_i0  = np.digitize(state[0], x)
        s_i1  = np.digitize(state[1], y)
        s_i2  = np.digitize(state[2], w)

        terminated = False
        
        score = 0
        steps = 0

        while (not terminated and steps < 1000):

            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
                action_idx = np.digitize(action, a)
            else:
                action_idx = np.argmax(q[s_i0, s_i1, s_i2, :])
                action = a[action_idx] if action_idx != len(a) else a[action_idx-1]

            new_state, reward, terminated, truncated, info = env.step([action])

            ns_i0  = np.digitize(new_state[0], x)
            ns_i1  = np.digitize(new_state[1], y)
            ns_i2  = np.digitize(new_state[2], w)

            if is_training:
                q_n = q[s_i0, s_i1, s_i2, action_idx]
                q_n += alpha*(reward + gamma*np.max(q[ns_i0, ns_i1, ns_i2,:]) - q_n)
                q[s_i0, s_i1, s_i2, action_idx] = q_n

            state = new_state
            
            s_i0 = ns_i0
            s_i1 = ns_i1
            s_i2 = ns_i2

            score += reward
            
            steps += 1
        
        score_list.append(score)
        
        if is_training:
            if i != 0 and i % 100 == 0:
                mean_score = np.mean(score_list[i-100:i])
                
                # save q table
                if mean_score > best_mean_score:
                    best_mean_score = mean_score
                    
                    f = open('pendulum.pkl','wb')
                    pickle.dump(q, f)
                    f.close()
                
                print(f'Episode: {i}, Epsilon: {epsilon:0.2f}, Mean score: {mean_score:0.1f}')
                
                # save mean_score_list vs episode number
                mean_score_list = []
                
                for j in range(100,i+1):
                    mean_score_list.append(np.mean(score_list[j-100:j]))
                
                plt.plot(mean_score_list)
                plt.xlabel('Episode')
                plt.ylabel('Total rewards')
                plt.savefig(f'pendulum_ql.png')

                filewrite = open('pendulum_ql.tec', 'w')

                for ii in range(len(mean_score_list)):
                    filewrite.write(f'{ii}\t{mean_score_list[ii]}\n')
                
                filewrite.close()
        else:
            print(f'Episode: {i} Score: {score:0.1f}')

        epsilon = max(epsilon - epsilon_decay_rate, 0.05)

    env.close()

    end = time.time()
    print(' ')
    print(f'Total runtime of the training is {(end - start):0.1f} seconds')
    print(' ')

if __name__ == '__main__':
    if not os.path.exists('pendulum.pkl'):
        run(5000) # time of execution: 600 seconds
    else:
        run(1, is_training=False, render=True)
