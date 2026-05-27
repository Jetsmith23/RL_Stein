import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import pickle

def run(episodes, is_training = True, render=False,isSlippery=False):

    # define the environment
    env = gym.make('FrozenLake-v1', map_name="8x8", is_slippery=isSlippery,
                   render_mode='human' if render else None, max_episode_steps=300)

    # Initialize the q matrix
    if (is_training):
        q = np.zeros((env.observation_space.n, env.action_space.n)) # inits a 64 by 4
    else:
        if not isSlippery:
            f = open('frozen_lake8x8.pkl','rb')
        else:
            f = open('frozen_lake8x8_Slip.pkl','rb')
        q = pickle.load(f)
        f.close()

    # set the hyper paramters
    learningRate = 0.3 # alpha or learning rate
    dicountFactor = 0.99 # gamma or discount factor.
    # Set the epsilon greedy policy
    epsilon = 1 # 1 = 100% random actions
    epsilon_decay_rate = 0.99982 # Epsilon decay rate
    min_epsilon = 0.01
    step_penalty = -0.001
    rng = np.random.default_rng()  #random number generator

    # Keep track of rewards
    rewards_per_episode = np.zeros(episodes)
    q_change_per_episode = np.zeros(episodes)

    for i in range(episodes):
        # Reset the environment
        state = env.reset()[0] # states: 0 to 63 0=top left, 63 = bottom right corner
        terminated=False # True when fall in hole or reach the goal
        truncated = False # True when actions > 200
        episode_reward = 0
        got_goal = False
        total_q_delta = 0
        step_count = 0

        while( not terminated and not truncated):
            
             # Interaction
            if is_training and rng.random() < epsilon:
                action = env.action_space.sample() #actions: 0=left, 1=down, 2=right, 3=up
            else:
                action = np.argmax(q[state,:])

            # Step forward
            new_state,reward,terminated,truncated,_ = env.step(action)

            # Try adding a penalty for falling in a hole
            if terminated and reward == 0:
                reward = -1.0
            elif not terminated and reward == 0:
                reward = step_penalty

            if reward == 1:
                got_goal = True

            episode_reward += reward

            if is_training:
                # Calculated predicted quality
                oldq = q[state,action]
                predQ = reward + dicountFactor * np.max(q[new_state,:])

                # Update Q table
                q[state,action] = q[state,action] + learningRate * (predQ - oldq)

                # Track the change in q
                total_q_delta += abs(q[state,action] - oldq)
                step_count+= 1
                
            # Update state
            state = new_state

        # Record average Q-table change
        if is_training and step_count > 0:
            q_change_per_episode[i] = total_q_delta / step_count

        # Decay exploration
        if is_training:
            epsilon = max( epsilon * epsilon_decay_rate, min_epsilon)

            if (epsilon == min_epsilon):
                learningRate = 0.0001

        if got_goal == 1:
            rewards_per_episode[i] = 1

        if np.mod(i,1000) == 0:
            print(f"On Episode {i} | epsilon {epsilon:.4f} | Avg Q-Change: {q_change_per_episode[i]:.6f}")

    env.close()

    # --- Plotting Subplots (Success Rate & Convergence) ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # Plot 1: Successes
    sum_rewards = np.zeros(episodes) 
    for t in range(episodes): 
        sum_rewards[t] = np.sum(rewards_per_episode[max(0, t-100):t+1]) 
    ax1.plot(sum_rewards, '-', color='tab:blue') 
    ax1.set_ylabel('Successes In Last 100 Ep.') 
    ax1.grid(True) 
    ax1.set_title('Training Progress Metrics')

    # Plot 2: Q-Table Changes
    ax2.plot(q_change_per_episode, '-', color='tab:orange', alpha=0.6)
    ax2.set_xlabel('Iteration') 
    ax2.set_ylabel('Avg Absolute Q-Change') 
    ax2.grid(True)

    plt.tight_layout()
    img_name = 'frozen_lake8x8_Slip_metrics.png' if isSlippery else 'frozen_lake8x8_metrics.png'
    plt.savefig(img_name) 
    plt.close()

    if is_training:
        if not isSlippery:
            f = open("frozen_lake8x8.pkl","wb")
        else:
            f = open("frozen_lake8x8_Slip.pkl","wb")
        pickle.dump(q,f)
        f.close()

if __name__ == "__main__":
    # run(10, is_training=False, render=True)
    run(5, is_training=False, render=True, isSlippery=True)