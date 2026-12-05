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
    
    env = gym.make('MountainCarContinuous-v0', render_mode='human' if render else None)

    alpha = 0.9 # learning rate
    gamma = 0.9 # discount factor
	
    epsilon = 1.0
    epsilon_decay_rate = 0.001
	
    pos_space = np.linspace(env.observation_space.low[0], env.observation_space.high[0], 20)
    vel_space = np.linspace(env.observation_space.low[1], env.observation_space.high[1], 20)

    act_space = np.linspace(env.action_space.low[0], env.action_space.high[0], 10)

    if(is_training):
        q = np.zeros((len(pos_space)+1, len(vel_space)+1, len(act_space)+1))
    else:
        f = open('mountaincar.pkl', 'rb')
        q = pickle.load(f)
        f.close()

    best_mean_score = -1E6
    score_list = []
	
    for i in range(episodes):
        state = env.reset()[0]      # Starting position, starting velocity always 0
        state_p = np.digitize(state[0], pos_space)
        state_v = np.digitize(state[1], vel_space)

        terminated = False
		
        score = 0
        steps = 0

        while (not terminated and steps < 5000):

            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
                action_idx = np.digitize(action, act_space)
            else:
                action_idx = np.argmax(q[state_p, state_v, :])
                action = act_space[action_idx] if action_idx != len(act_space) else act_space[action_idx-1]

            new_state, reward, terminated, truncated, info = env.step(np.array([action]))

            new_state_p = np.digitize(new_state[0], pos_space)
            new_state_v = np.digitize(new_state[1], vel_space)

            if is_training:
                q_n = q[state_p, state_v, action_idx]
                q_n += alpha*(reward + gamma*np.max(q[new_state_p, new_state_v,:]) - q_n)
                q[state_p, state_v, action_idx] = q_n

            state = new_state
			
            state_p = new_state_p
            state_v = new_state_v

            score += reward
            steps += 1

        score_list.append(score)

        if is_training:
            if i != 0 and i % 100 == 0:
            
                mean_score = np.mean(score_list[i-100:i])
                
                # save q table
                if mean_score > best_mean_score:
                    best_mean_score = mean_score
                    f = open('mountaincar.pkl','wb')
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
                plt.savefig(f'mountaincar_ql.png')

                filewrite = open('mountaincar_ql.tec', 'w')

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
    if not os.path.exists('mountaincar.pkl'):
        run(2000) # time of execution: 380 seconds
    else:
        run(1,is_training=False, render=True)
