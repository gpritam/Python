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

    env = gym.make('LunarLander-v3', render_mode='human' if render else None)
    
    alpha = 0.10 # learning rate
    gamma = 0.99 # discount factor

    epsilon = 1.0
    epsilon_decay_rate = 0.000005
	
    # Divide observation space into discrete segments
    divisions = 5
    
    x  = np.linspace(env.observation_space.low[0], env.observation_space.high[0], divisions)
    y  = np.linspace(env.observation_space.low[1], env.observation_space.high[1], divisions)
    u  = np.linspace(env.observation_space.low[2], env.observation_space.high[2], divisions)
    v  = np.linspace(env.observation_space.low[3], env.observation_space.high[3], divisions)
    theta  = np.linspace(env.observation_space.low[4], env.observation_space.high[4], divisions)
    omega  = np.linspace(env.observation_space.low[5], env.observation_space.high[5], divisions)
    left_leg   = np.linspace(0.5, 1.0, 1, endpoint=False)
    right_leg  = np.linspace(0.5, 1.0, 1, endpoint=False)

    if(is_training):
        q = np.zeros((len(x)+1,len(y)+1,len(u)+1,len(v)+1,len(theta)+1,len(omega)+1,len(left_leg)+1,len(right_leg)+1,env.action_space.n))
    else:
        f = open('lunarlander.pkl', 'rb')
        q = pickle.load(f)
        f.close()

    best_mean_score = -1E6

    score_list = []

    for i in range(episodes):
        state = env.reset()[0]

        s_i0  = np.digitize(state[0], x)
        s_i1  = np.digitize(state[1], y)
        s_i2  = np.digitize(state[2], u)
        s_i3  = np.digitize(state[3], v)
        s_i4  = np.digitize(state[4], theta)
        s_i5  = np.digitize(state[5], omega)
        s_i6  = np.digitize(state[6], left_leg)
        s_i7  = np.digitize(state[7], right_leg)
		
        terminated = False
        
        score = 0
        steps = 0

        while (not terminated and steps < 1000):
            
            if is_training and np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, s_i6, s_i7, :])

            new_state, reward, terminated, truncated, info = env.step(action)

            ns_i0  = np.digitize(new_state[0], x)
            ns_i1  = np.digitize(new_state[1], y)
            ns_i2  = np.digitize(new_state[2], u)
            ns_i3  = np.digitize(new_state[3], v)
            ns_i4  = np.digitize(new_state[4], theta)
            ns_i5  = np.digitize(new_state[5], omega)
            ns_i6  = np.digitize(new_state[6], left_leg)
            ns_i7  = np.digitize(new_state[7], right_leg)

            if is_training:
                q_n = q[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, s_i6, s_i7, action]
                q_n += alpha*(reward + gamma*np.max(q[ns_i0, ns_i1, ns_i2, ns_i3, ns_i4, ns_i5, ns_i6, ns_i7, :]) - q_n)
                q[s_i0, s_i1, s_i2, s_i3, s_i4, s_i5, s_i6, s_i7, action] = q_n

            state = new_state
            
            s_i0 = ns_i0
            s_i1 = ns_i1
            s_i2 = ns_i2
            s_i3 = ns_i3
            s_i4 = ns_i4
            s_i5 = ns_i5
            s_i6 = ns_i6
            s_i7 = ns_i7
            
            score += reward
            
            steps += 1

        score_list.append(score)
        
        if is_training:
            if i != 0 and i % 1000 == 0:
                mean_score = np.mean(score_list[i-1000:i])
                
                # save q table
                if mean_score > best_mean_score:
                    best_mean_score = mean_score
                    
                    f = open('lunarlander.pkl','wb')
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
                plt.savefig(f'lunarlander_ql.png')

                filewrite = open('lunarlander_ql.tec', 'w')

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
    if not os.path.exists('lunarlander.pkl'):
        run(75000) # time of execution: 1276 seconds
    else:
        run(10, is_training=False, render=True)
