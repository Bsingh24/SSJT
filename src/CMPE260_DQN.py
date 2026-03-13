import os
import sys
import traci
import time
import numpy as np
import csv
import pickle 
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, Flatten, Dense, BatchNormalization, Dropout
from collections import deque
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
import random
import argparse
import torch
from torch import nn
from torch import optim
from torch.distributions.categorical import Categorical

# find the SUMO installation path dynamically
def find_sumo_home():
    # List of common installation paths for SUMO
    common_paths = [
        r"C:\Program Files (x86)\Eclipse\Sumo",
        r"C:\Program Files\Eclipse\Sumo",
        r"C:\SUMO",
        r"/usr/share/sumo",
        r"/usr/local/share/sumo"
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            return path

    # Prompt the user to enter the SUMO path if not found
    print("SUMO installation path not found. Please provide the path manually:")
    user_path = input("Enter the SUMO installation directory: ").strip()
    if os.path.exists(user_path):
        return user_path
    else:
        sys.exit("Invalid path provided. Exiting.")

# Set the SUMO_HOME environment variable
SUMO_HOME = find_sumo_home()
os.environ['SUMO_HOME'] = SUMO_HOME

# Verify the tools path and append it to sys.path
tools = os.path.join(SUMO_HOME, 'tools')
if os.path.exists(tools):
    sys.path.append(tools)
else:
    sys.exit("Could not find SUMO 'tools' directory. Please check your SUMO installation.")

# Print the detected or entered SUMO_HOME path
print(f"SUMO_HOME is set to: {SUMO_HOME}")

script_dir = os.path.dirname(os.path.abspath(__file__))

# Create the absolute path to the SUMO configuration file
sumo_config = os.path.join(script_dir, "../data/road_simulation.sumocfg")

traffic_light_id = 'cluster_3537469717_3537469718_3537469719_5889306432_#1more'

# Start SUMO
def start_sumo(sumo_binary, sumo_config, traffic_scale, mode="gui"):
    try:
        if mode == "gui":
            print("\nStarting SUMO with GUI...")
            traci.start([
                sumo_binary,
                "-c", sumo_config,
                "--start",
                f"--scale={traffic_scale}",
                "--quit-on-end"
            ])
            print("\nSUMO started with GUI.")
        elif mode == "nogui":
            print("\nStarting SUMO without GUI...")
            traci.start([
                sumo_binary,
                "-c", sumo_config,
                "--start",
                f"--scale={traffic_scale}",
                "--quit-on-end"
            ])
            print("\nSUMO started without GUI.")
        else:
            raise ValueError("Invalid mode specified. Use 'gui' or 'nogui'.")
    except traci.TraCIException:
        traci.close()
        time.sleep(1)
        # Retry starting SUMO in case of failure
        if mode == "gui":
            print("\nRetrying to start SUMO with GUI...")
            traci.start([
                sumo_binary,
                "-c", sumo_config,
                "--start",
                f"--scale={traffic_scale}",
                "--quit-on-end"
            ])
            print("\nSUMO started with GUI.")
        elif mode == "nogui":
            print("\nRetrying to start SUMO without GUI...")
            traci.start([
                sumo_binary,
                "-c", sumo_config,
                "--start",
                f"--scale={traffic_scale}",
                "--quit-on-end"
            ])
            print("\nSUMO started without GUI.")

# State representation
def get_state():
    state = []
    traffic_light_phase = traci.trafficlight.getPhase(traffic_light_id)  # Get current traffic light phase
    for lane_id in traci.trafficlight.getControlledLanes(traffic_light_id):
        num_vehicles = traci.lane.getLastStepVehicleNumber(lane_id)
        avg_speed = traci.lane.getLastStepMeanSpeed(lane_id)
        waiting_time = traci.lane.getWaitingTime(lane_id)
        lane_length = traci.lane.getLength(lane_id)
        lane_density = num_vehicles / lane_length if lane_length > 0 else 0
        occupancy = traci.lane.getLastStepOccupancy(lane_id)
        flow = num_vehicles / max(1, occupancy)

        state.extend([num_vehicles, avg_speed, waiting_time, lane_density, flow])

    state.append(traffic_light_phase)  # Add traffic light phase to state
    return np.array(state)

# Function to apply the selected action and keep the phase active for a set duration
def apply_action(action, phase_duration=10): 
    if action == 0:
        traci.trafficlight.setPhase(traffic_light_id, 0)  # Green phase for main road
    elif action == 1:
        traci.trafficlight.setPhase(traffic_light_id, 2)  # Green phase for side road 1
    elif action == 2:
        traci.trafficlight.setPhase(traffic_light_id, 4)  # Green phase for side road 2
    elif action == 3:
        traci.trafficlight.setPhase(traffic_light_id, 6)  # Green phase for side road 3

    traci.simulationStep()  

def calculate_reward(waiting_time_penalty=0.5, vehicle_penalty=0.1, distance_reward_weight=1.0):
    total_waiting_time = 0
    total_distance_traveled = 0
    total_vehicles = 0

    for lane_id in traci.trafficlight.getControlledLanes(traffic_light_id):
        waiting_time = traci.lane.getWaitingTime(lane_id)
        num_vehicles = traci.lane.getLastStepVehicleNumber(lane_id)
        total_waiting_time += waiting_time
        total_vehicles += num_vehicles

        vehicles = traci.lane.getLastStepVehicleIDs(lane_id)
        for vehicle_id in vehicles:
            distance = traci.vehicle.getDistance(vehicle_id)
            total_distance_traveled += distance

    if total_vehicles > 0:
        avg_waiting_time = total_waiting_time / total_vehicles
        avg_distance_traveled = total_distance_traveled / total_vehicles
        reward = (avg_distance_traveled * distance_reward_weight) - (avg_waiting_time * waiting_time_penalty) - (total_vehicles * vehicle_penalty)
    else:
        reward = 0

    return reward
    
def check_termination_condition(max_steps=3600, max_vehicles=5000, threshold=0.1, reward_history=None, waiting_time_history=None):
    # Check if the simulation has reached the maximum number of steps
    if traci.simulation.getTime() >= max_steps:
        return True

    # Check if the number of vehicles has reached the maximum threshold
    total_vehicles = sum(traci.lane.getLastStepVehicleNumber(lane_id) for lane_id in traci.trafficlight.getControlledLanes(traffic_light_id))
    if total_vehicles >= max_vehicles:
        return True

    # Steady-state detection based on reward and waiting time history
    if reward_history and waiting_time_history:
        # Check if the change in reward and waiting time is below the threshold over the last few steps
        if len(reward_history) > 10: 
            avg_reward_change = abs(reward_history[-1] - reward_history[-2]) if len(reward_history) > 1 else 0
            avg_waiting_time_change = abs(waiting_time_history[-1] - waiting_time_history[-2]) if len(waiting_time_history) > 1 else 0
            
            if avg_reward_change < threshold and avg_waiting_time_change < threshold:
                return True

    return False


class ActorCritic(nn.Module):
    def __init__(self, obs_size, act_size):
        super().__init__()
        
        self.policy_layers = nn.Sequential(nn.Linear(obs_size, 64),
                                           nn.ReLU(),
                                           nn.Linear(64, 64),
                                           nn.ReLU(),
                                           nn.Linear(64, 64),
                                           nn.ReLU(),
                                           nn.Linear(64, act_size))
        
        self.value_layers = nn.Sequential(nn.Linear(obs_size, 64),
                                          nn.ReLU(),
                                          nn.Linear(64, 64),
                                          nn.ReLU(),
                                          nn.Linear(64, 64),
                                          nn.ReLU(),
                                          nn.Linear(64, 1))
    
    def value(self, obs):
        value = self.value_layers(obs)
        return value
    
    def policy(self, obs):
        policy = self.policy_layers(obs)
        return policy
    
    def forward(self, obs):
        policy_logits = self.policy_layers(obs)
        value = self.value_layers(obs)
        return policy_logits, value



class PPOTrainer():
    def __init__(self, actor_critic, clip=0.2, kl = 0.01, max_policy_iters = 80, max_value_iters = 80, policy_lr = 3e-4, value_lr = 1e-2):
        self.ac = actor_critic
        self.clip = clip # Clip Surrogate range value: Setting the range of values the new policy can be in, maximizing loss to improve policy
        self.kl = kl # KL divergence: How different can the new policy be from the previous (based on probability distributions)
        self.max_policy_iters = max_policy_iters # How many times we want to update policy
        self.max_value_iters = max_value_iters # How many times we want to update value
        
        # Collect NN Parameters for both NN and set their learning rate with ADAM 
        policy_params = list(self.ac.policy_layers.parameters())
        self.policy_optim = optim.Adam(policy_params, lr = policy_lr)
        
        value_params = list(self.ac.value_layers.parameters())
        self.value_optim = optim.Adam(value_params, lr = value_lr)
    
    # Train policy with experiences
    def train_policy(self, obs, act, old_log_probs, gaes):
        for _ in range(self.max_policy_iters):
            self.policy_optim.zero_grad()

            # Gather new probability distributions
            new_logits = self.ac.policy(obs)
            new_logits = Categorical(logits = new_logits)
            # Get the loss of each action 
            new_log_probs = new_logits.log_prob(act)

            # Get policy ratio (since we take log probabilities, we can take e^new-old rather than dividing new distribution over old distribution)
            policy_ratio = torch.exp(new_log_probs - old_log_probs)
            # Clip the values in policy ratio to be within a certain range (Here its 0.8 to 1.2)
            clipped_ratio = policy_ratio.clamp(1 - self.clip, 1 + self.clip)

            # Formula for loss: Probability Ratio * Advantage Function
            clipped_loss = clipped_ratio * gaes
            full_loss = policy_ratio * gaes
            # Essentially maximizing Surrogate Objective to get improved policy
            policy_loss = -torch.min(full_loss, clipped_loss).mean()
            # Compute gradient
            policy_loss.backward()
            # Update Model
            self.policy_optim.step()
            # Compare the difference between old and new. If the difference is too large, we stop updating. Preventing
            # the new policy from swaying away from the old policy
            kl_div = (old_log_probs - new_log_probs).mean()
            if kl_div >= self.kl:
                break
    
    def train_value(self, obs, discount_reward):
        
        for _ in range(self.max_value_iters):
            self.value_optim.zero_grad()
            # Get new values
            values = self.ac.value(obs)
            # Formula: (Rewards - new Values)^2 <- Rewards are discounted
            value_loss = (discount_reward - values)**2
            value_loss = value_loss.mean()
            # Compute Gradient and update
            value_loss.backward()
            self.value_optim.step()


# Discount Rewards so that older rewards do not impact current policy as much
def discount_rewards(rewards, discount = 0.95):
    new_rewards = [float(rewards[-1])]
    for i in reversed(range(len(rewards) - 1)):
        # Formula: Reward + Discount * New Reward (Will be plugged into Value Loss Formula)
        new_rewards.append(float(rewards[i]) + discount * new_rewards[-1])
    # Return in reverse order
    return np.array(new_rewards[::-1])

# Advantage function for updating policy
def calculate_gaes(rewards, values, discount = 0.99, decay = 0.97):
    # Get next values by shifting everything left, removing the first value, adding a 0 at the end to maintain same size
    next_values = np.concatenate([values[1:], [0]])
    # Formula for Temporal Difference (TD): Reward + Discount * Value_s_t+1 - Value_s_t
    TD = [rew + discount * next_val - val for rew, val, next_val in zip(rewards, values, next_values)]
    
    gaes = [TD[-1]]
    # Formula for GAE: TD + decay * discount * current GAE
    for i in reversed(range(len(TD) - 1)):
        gaes.append(TD[i] + decay * discount * gaes[-1])
    
    # Return in reverse order
    return np.array(gaes[::-1])



# Collecting environment observations and actions taken
def rollout(model,sumo_binary, sumo_config, mode, traffic_scale, max_steps=100, DEVICE='cpu'):
    train_data = [[], [], [], [], []] # Observations, Actions, Reward, Values, Probability of actions 
    if sumo_binary == 'sumo':
        traci.close()
        start_sumo(sumo_binary, sumo_config, traffic_scale, mode) # Reset the environment if we are not loading simulation
    else:
        max_steps = 50
    obs = get_state() # Get the state
    
    ep_reward = 0
    done = False # Termination state
    total_waiting_time = 0
    total_vehicles = 0
    
    for _ in range(max_steps):
        # Collect our policy and value results from the Actor-Critic NN
        logits, val = model(torch.tensor([obs], dtype=torch.float32, device=DEVICE))
        # Get the probability distribution of actions
        act_distribution = Categorical(logits=logits)
        # Sample an action
        act = act_distribution.sample()
        # Loss of an action
        act_log_prob = act_distribution.log_prob(act).item()
        
        act, val = act.item(), val.item()
        # Apply the action, get the reward, next state and check if we need to terminate simulation
        apply_action(act, phase_duration=15)
        reward = calculate_reward()
        next_state = get_state()
        done = check_termination_condition(max_steps = 6000)
        
        # Record information gathered, observations we had, actions taken, reward, value, and the probabilty of said actions
        for i, item in enumerate((obs, act, reward, val, act_log_prob)):
            train_data[i].append(item)
            
        # Set obs to current state after actions
        obs = next_state
        # Collect rewards 
        ep_reward += reward
        
        # Collect information for average waiting time
        for lane_id in traci.trafficlight.getControlledLanes(traffic_light_id):
            total_waiting_time += traci.lane.getWaitingTime(lane_id)
            total_vehicles += traci.lane.getLastStepVehicleNumber(lane_id)
        

        if done:
            break
    
    if total_vehicles > 0:
        avg_waiting_time = total_waiting_time / total_vehicles
    else:
        avg_waiting_time = 0  # No vehicles
    
    train_data = [np.asarray(x) for x in train_data]
    # Calculate advantage function using Reward and Values
    train_data[3] = calculate_gaes(train_data[2], train_data[3])
    
            
    return train_data, ep_reward, avg_waiting_time


def PPO_TRAIN(episodes, model, sumo_binary, sumo_config, traffic_scale, mode, DEVICE='cpu'):
    n_episodes = episodes
    print_update = 10
    ep_rewards = []
    avg_waiting_times = []
    model = model.to(DEVICE)
    ppo = PPOTrainer(model, policy_lr = 3e-4, value_lr = 3e-4, kl = 0.02, max_policy_iters = 40, max_value_iters = 40)

    for episode_idx in range(n_episodes):
        train_data, reward, avg_waiting_time = rollout(model, sumo_binary, sumo_config, traffic_scale, mode)
        ep_rewards.append(reward)
        avg_waiting_times.append(avg_waiting_time)
        
        # Randomize data to prevent overfitting, a subsitution to adding noise
        random_idx = np.random.permutation(len(train_data[0]))
        
        #Policy Parameters
        obs = torch.tensor(train_data[0][random_idx], dtype=torch.float32, device=DEVICE)
        acts = torch.tensor(train_data[1][random_idx], dtype=torch.int32, device=DEVICE)
        gaes = torch.tensor(train_data[3][random_idx], dtype=torch.float32, device=DEVICE)
        act_probs = torch.tensor(train_data[4][random_idx], dtype=torch.float32, device=DEVICE)
        
        # Value Parameters
        returns = discount_rewards(train_data[2])[random_idx]
        returns = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        
        # Updating the Policy and Value based on Loss
        ppo.train_policy(obs, acts, act_probs, gaes)
        ppo.train_value(obs, returns)
        
        # Print every 10 episodes
        if(episode_idx + 1)  % print_update == 0:
            print('Episode {} | Avg Reward {:.1f} | Avg Waiting Time {:.1f}'.format(episode_idx + 1, np.mean(ep_rewards[-1]), np.mean(avg_waiting_times[-1])))


    save_dir = 'save/model-PPO' 

    # Create the directory if it doesn't exist
    os.makedirs(save_dir, exist_ok=True)

    # Save the model
    model_path = os.path.join(save_dir, 'ppo_agent_model.pkl')
    with open(model_path, 'wb') as model_file:
        pickle.dump(ppo, model_file)
        print(f"Model saved to '{model_path}'.")

    # Save results to CSV
    results_path = os.path.join(save_dir, 'results.csv')
    with open(results_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Episode', 'Total Reward', 'Avg Waiting Time'])
        for i in range(n_episodes):
            writer.writerow([i + 1, ep_rewards[i], avg_waiting_times[i]])

    print(f"Training results saved to '{results_path}'.")

    # Close Simulation
    traci.close()

    return ep_rewards, avg_waiting_times




################################################################################################



def build_dqn_model(state_size, action_size):
    model = Sequential()
    model.add(Input(shape=(state_size,)))

    # Adding Batch Normalization
    model.add(Dense(64, activation='relu'))
    model.add(BatchNormalization())  # Batch Normalization layer

    # Adding Dropout
    model.add(Dropout(0.2))  # Dropout layer with 20% dropout rate

    model.add(Dense(64, activation='relu'))
    model.add(BatchNormalization())  # Batch Normalization layer
    model.add(Dropout(0.2))  # Dropout layer with 20% dropout rate

    model.add(Dense(action_size, activation='linear'))  # Output layer
    model.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005))
    return model

class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = []
        self.gamma = 0.98  # Discount factor
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995  # Decay rate for exploration
        self.model = build_dqn_model(state_size, action_size)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        act_values = self.model.predict(state, verbose=0)
        return np.argmax(act_values[0])

    def replay(self, batch_size):
        if len(self.memory) > batch_size:
            minibatch = random.sample(self.memory, batch_size)  # Sampling a random batch
            for state, action, reward, next_state, done in minibatch:
                target = reward
                if not done:
                    target = reward + self.gamma * np.amax(self.model.predict(next_state, verbose=0)[0])  # Bellman equation
                target_f = self.model.predict(state, verbose=0)
                target_f[0][action] = target
                self.model.fit(state, target_f, epochs=1, verbose=0)

            # Reduce epsilon over time for exploration
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay

def main(model_type, episodes, traffic_scale, sumo_binary, mode):
    # Check if Tensorflow is using GPU or CPU
    print("TensorFlow version:", tf.__version__)
    devices = tf.config.list_physical_devices('GPU')
    if devices:
        print("\nTensorFlow is using the following GPU(s):")
        for device in devices:
            print(device)
    else:
        print("\nTensorFlow is not using a GPU.")

    # Initialize SUMO and agent with the specified traffic scale
    start_sumo(sumo_binary, sumo_config, traffic_scale, mode)

    state = get_state()
    state_size = len(state)
    action_size = 4 

    if model_type == 'DQN':
        agent = DQNAgent(state_size, action_size)

        batch_size = 32
        total_rewards = [] 
        avg_waiting_times = []  

        # Record start time
        start_time = time.time()

        for e in range(episodes):
            # Reset episode reward and state
            total_reward = 0
            total_waiting_time = 0
            total_vehicles = 0
            done = False

            # Run the simulation until the termination condition is met (e.g., 3600 seconds)
            while not done:
                state = get_state()  # Get the current state of the simulation
                state = np.reshape(state, [1, state_size])  # Reshape for model input
                
                # Perform action based on the current state
                action = agent.act(state)
                apply_action(action, phase_duration=15)
                
                # Advance the simulation by one step
                traci.simulationStep()

                # Calculate the reward for the current simulation step
                reward = calculate_reward()
                done = check_termination_condition()  # Check if the episode should stop
                
                # Store the transition in memory
                agent.remember(state, action, reward, state, done)
                
                # Update the state for the next step
                total_reward += reward

                # Track total waiting time and vehicles for averaging at the end of the episode
                for lane_id in traci.trafficlight.getControlledLanes(traffic_light_id):
                    total_waiting_time += traci.lane.getWaitingTime(lane_id)
                    total_vehicles += traci.lane.getLastStepVehicleNumber(lane_id)

            # Calculate the average waiting time for the episode
            if total_vehicles > 0:
                avg_waiting_time = total_waiting_time / total_vehicles
            else:
                avg_waiting_time = 0  # No vehicles

            avg_waiting_times.append(avg_waiting_time)
            total_rewards.append(total_reward)

            # Train the agent
            agent.replay(batch_size)

            print(f"Episode {e + 1}/{episodes}, Total Reward: {total_reward:.2f}, Avg Waiting Time: {avg_waiting_time:.2f}, Epsilon: {agent.epsilon:.4f}")

        save_dir = 'save/model-DQN' 

        # Create the directory if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

        # Save the model
        model_path = os.path.join(save_dir, 'dqn_agent_model.pkl')
        with open(model_path, 'wb') as model_file:
            pickle.dump(agent, model_file)
            print(f"Model saved to '{model_path}'.")

        # Save results to CSV
        results_path = os.path.join(save_dir, 'results.csv')
        with open(results_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Episode', 'Total Reward', 'Avg Waiting Time'])
            for i in range(episodes):
                writer.writerow([i + 1, total_rewards[i], avg_waiting_times[i]])

        print(f"Training results saved to '{results_path}'.")

        # Close SUMO after training
        traci.close()

        # Record the end time and calculate elapsed time
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Training completed in {elapsed_time:.2f} seconds ({elapsed_time / 60:.2f} minutes).")

        output_dir = "support"

        # Create the directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Visualization of total rewards over episodes
        plt.figure()
        plt.plot(total_rewards)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('DQN Training Progress: Total Reward Over Episodes')

        # Set y-axis limits to zoom in on the reward range (500 to 2000)
        plt.ylim(500, 2000)  # Adjust y-axis range to fit reward values

        # Save the plot 
        plt.savefig(os.path.join(output_dir, 'total_rewards_plot.png'))

        # Visualization of average waiting times over episodes
        plt.figure()
        plt.plot(avg_waiting_times)
        plt.xlabel('Episode')
        plt.ylabel('Average Waiting Time')
        plt.title('Average Waiting Time per Episode')

        # Save the plot
        plt.savefig(os.path.join(output_dir, 'avg_waiting_times_plot.png'))
    
    else:
        agent = ActorCritic(state_size, action_size)
        ep_rewards, avg_waiting_times = PPO_TRAIN(episodes, agent, sumo_binary, sumo_config, traffic_scale)
        output_dir = "support"

        # Create the directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)

        # Visualization of total rewards over episodes
        plt.plot(ep_rewards)
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('PPO Training Progress: Total Reward Over Episodes') if sumo_binary == 'sumo' else plt.title("PPO Training Progress: Total Reward Over Episodes (Without Reset)")

        # Save the plot 
        plt.savefig(os.path.join(output_dir, 'PPO_total_rewards_plot.png')) if sumo_binary == 'sumo' else plt.savefig(os.path.join(output_dir, 'PPO_total_rewards_plot_NoReset.png'))
        plt.show() 

        # Visualization of average waiting times over episodes
        plt.plot(avg_waiting_times)
        plt.xlabel('Episode')
        plt.ylabel('Average Waiting Time')
        plt.title('Average Waiting Time per Episode (With Reset)') if sumo_binary == 'sumo' else plt.title('Average Waiting Time per Episode (Without Reset)')

        # Save the plot
        plt.savefig(os.path.join(output_dir, 'PPO_avg_waiting_times_plot.png'))  if sumo_binary == 'sumo' else plt.savefig(os.path.join(output_dir, 'PPO_avg_waiting_times_plot_NoReset.png'))
        plt.show()  # Display the plot

if __name__ == "__main__":
    
    # Setup argument parser
    parser = argparse.ArgumentParser(description='SUMO Traffic Light Simulation (SSJT)')
    parser.add_argument('--mode', choices=['gui', 'nogui'], default='gui',
                        help='SUMO simulation mode (default: gui)')
    parser.add_argument("--model", choices=["DQN", "PPO"], required=True, 
                        help="Model type: DQN or PPO")
    parser.add_argument('--episodes', type=int, default=100, 
                        help='Number of training episodes (default: 100)')
    parser.add_argument('--scale', type=float, default=2.5, 
                        help='Traffic scale factor (default: 2.5)')
    
    # Parse arguments
    args = parser.parse_args()

    # Determine SUMO binary based on mode
    sumo_binary = 'sumo-gui' if args.mode == 'gui' else 'sumo'

    # Run main function with specified parameters
    main(
        episodes=args.episodes, 
        traffic_scale=args.scale, 
        sumo_binary=sumo_binary,
        model_type=args.model,
        mode=args.mode
    )
