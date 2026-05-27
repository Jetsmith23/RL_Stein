import gymnasium as gym
import math
import random
import matplotlib
import numpy as np
import matplotlib
matplotlib.use('Agg') # Forces all plots to render in background memory
import matplotlib.pyplot as plt
from collections import namedtuple, deque
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Set up the transition tuple
transition = namedtuple('Transition',('state','action','next_state','reward'))

# Set up the Replay Memory Class
class ReplayMemory(object):
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    
    def __len__(self):
        return len(self.memory)

# Define the Deep Q MLP
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(n_observations, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions)
    )

    def forward(self, x):
        return self.net(x)

def select_action(env, state, policy_net, epsilon):    
    # Randomly sample
    sample = random.random()
    if sample > epsilon:
        with torch.no_grad():
            # Pick the highest q action
            action = policy_net(state).max(1).indices.view(1,1)
    else:
        # Randomly pick an action
        action = torch.tensor([[env.action_space.sample()]], dtype=torch.long)

    return action

def plot_durations(episode_durations, save_results=False):
    plt.figure(1)
    durations_t = torch.tensor(episode_durations, dtype=torch.float)
    plt.clf()
    plt.title('CartPole DQN Performance')
    plt.xlabel('Episode')
    plt.ylabel('Duration')
    plt.plot(durations_t.numpy(), '-o')
    plt.grid(True)
    
    # Take 100 episode averages and plot them
    if len(durations_t) >= 100:
        means = durations_t.unfold(0, 100, 1).mean(1).view(-1)
        means = torch.cat((torch.zeros(99), means))
        plt.plot(means.numpy())
        
    if save_results:
        plt.savefig('CartPolDQN.png')

def optimize_model(memory, policy_net, target_net, optimizer, batchSize=128, gamma=0.9):
    if len(memory) < batchSize:
        return
    
    transitions = memory.sample(batchSize)
    batch = transition(*zip(*transitions))

    # Compute a mask of non-final states
    non_final_mask = torch.tensor(tuple(map(lambda s: s is not None,
                                                batch.next_state)), dtype=torch.bool)
    
    non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])

    # torchify the tuple
    state_batch = torch.cat(batch.state)
    action_batch = torch.cat(batch.action)
    reward_batch = torch.cat(batch.reward)

    # Compute the policy nets prediction for the Q of each state, action pair
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Compute the value for all of the next states
    next_state_values = torch.zeros(batchSize)
    with torch.no_grad():
        # Get expected state values for the next states from the target net which is
        # essentially the Q table of yore
        next_state_values[non_final_mask] = target_net(non_final_next_states).max(1).values
    
    # Calculate the expected Q values using the Bellman equation
    expected_state_action_values = reward_batch + gamma * next_state_values

    # Now train the policy net using huber loss
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimizxe the model
    optimizer.zero_grad()
    loss.backward()

    # Protect from discontinuous jumps in reward
    # In-place gradient clipping
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), 100)
    optimizer.step()

def run(episodes, is_training = True, render=False):

    # define the environment
    env = gym.make('CartPole-v1', 
                   render_mode='human' if render else None)

    # set the hyper paramters
    batchSize = 128
    upRate = 0.005 # soft update LR of target network
    dicountFactor = 0.99 # gamma or discount factor.
    adamLR = 3e-4 # ADAM learning rate
    epsilon_decay_rate = 0.995
    min_epsilon = 0.01

    if is_training:
        epsilon = 1.0
    else:
        epsilon = 0.01

    # Get the number of actions
    n_actions = env.action_space.n
    state = env.reset()[0] 
    n_observations = len(state)

    if is_training:
        policy_net = DQN(n_observations, n_actions)
        target_net = DQN(n_observations, n_actions)
        target_net.load_state_dict(policy_net.state_dict())
    else:
        f = open('cartPolDQN.pkl','rb')
        (policy_net, target_net) = pickle.load(f)
        f.close()

    if is_training:
        # Define the optimizer
        optimizer = optim.AdamW(policy_net.parameters(), lr=adamLR, amsgrad=True)
        
        # Define the memory buffer
        memory = ReplayMemory(10000)

    # Initialize list for plotting
    episode_durations = []
   
    for i in range(episodes):
        # initialize the environment
        state = env.reset()[0] # states: 0 to 63 0=top left, 63 = bottom right corner
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        terminated=False # True when fall in hole or reach the goal
        truncated = False # True when actions > 200
        steps = 0

        while( not terminated and not truncated):
            
            # Select action
            action = select_action(env, state, policy_net, epsilon)

            # See the interaction
            observation, reward, terminated, truncated, _ = env.step(action.item())
            reward = torch.tensor([reward])
            
            # Modify the reward signal
            position = observation[0]
            angle = observation[2]

            # Base survival reward
            shaped_reward = 1.0

            # penalize cart position approaching rails
            position_penalty = (abs(position) / 2.4) ** 2
            shaped_reward -= 0.5 * position_penalty

            # penalize pole angle approaching +/- 12 deg (0.209 rad)
            angle_penalty = (abs(angle) / 0.209) ** 2
            shaped_reward -= 0.8 * angle_penalty

            # Convert the reward to a tensor
            reward = torch.tensor([shaped_reward], dtype=torch.float32)

            # See if done
            done = terminated or truncated
            
            # Set up the next state
            if terminated:
                next_state = None
            else:
                next_state = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)

            if is_training:
                # store the transition tuple into memory
                memory.push(state, action, next_state, reward)

            # Move to the next state
            state = next_state

            # Optimize the networks if training
            if is_training:
                optimize_model(memory, policy_net=policy_net, target_net=target_net,
                               optimizer=optimizer, batchSize=batchSize, gamma=dicountFactor)

                # Do a soft update of the target network
                # theta' = tau theta + (1-tau) * theta'
                target_net_state_dict = target_net.state_dict()
                policy_net_state_dict = policy_net.state_dict()
                for key in policy_net_state_dict:
                    target_net_state_dict[key] = policy_net_state_dict[key] * upRate + target_net_state_dict[key] * (1-upRate)
                target_net.load_state_dict(target_net_state_dict)

            steps += 1

            if done:
                break

        episode_durations.append(steps)

        if is_training:
            epsilon = max( epsilon * epsilon_decay_rate, min_epsilon)

        if (i % 50) == 0:
            print(f"Episode {i+1:4d} | Duration: {steps:3d} | Epsilon {epsilon:.4f}")

    env.close()
    print('Complete')
    plot_durations(episode_durations, save_results=True)

    if is_training:
        f = open("cartPolDQN.pkl","wb")
        pickle.dump((policy_net, target_net), f)
        f.close()

if __name__ == "__main__":
    TEST_MODE = False

    if TEST_MODE:
        import matplotlib
        matplotlib.use('TkAgg')
        print("Loading saved model to watch agent performance...")
        run(5, is_training=False, render=True)
    else:
        if torch.cuda.is_available() or torch.backends.mps.is_available():
            num_episodes = 1000
        else:
            num_episodes = 5

        run(num_episodes, is_training=True, render=True)