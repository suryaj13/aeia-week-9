import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torch.distributions import Normal

# Check if I can use my Mac GPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Running on: {device}")

# --- HELPERS ---
# This wrapper turns the game images into black and white 84x84
class SimplifyObs(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(1, 84, 84), dtype=np.uint8)

    def observation(self, obs):
        if isinstance(obs, tuple): obs = obs[0]
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=0)

# --- THE AGENTS ---

# Agent 1: The Random Baseline (Just guesses)
class RandomAgent:
    def __init__(self, env):
        self.action_space = env.action_space
    
    def get_action(self, state):
        # Just returns a random move
        return self.action_space.sample(), 0 

# Agent 2: My PPO Agent (The smart one from Task 8)
class SmartAgent(nn.Module):
    def __init__(self):
        super(SmartAgent, self).__init__()
        # The "Eyes" (CNN)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        # Calculate size automatically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 84, 84)
            self.cnn_out = self.cnn(dummy).shape[1]

        # The "Brain" (Fully Connected)
        self.fc = nn.Sequential(nn.Linear(self.cnn_out, 512), nn.ReLU())
        
        # Output heads
        self.actor = nn.Linear(512, 3) # Steering, Gas, Brake
        self.log_std = nn.Parameter(torch.zeros(1, 3)) # Variance
        self.critic = nn.Linear(512, 1) # Value function

    def get_action(self, state):
        x = self.cnn(state)
        x = self.fc(x)
        mu = torch.tanh(self.actor(x))
        std = self.log_std.exp()
        dist = Normal(mu, std)
        action = dist.sample()
        return action.detach(), dist.log_prob(action).sum(dim=1).detach()

    def evaluate(self, state, action):
        x = self.cnn(state)
        x = self.fc(x)
        mu = torch.tanh(self.actor(x))
        std = self.log_std.exp()
        dist = Normal(mu, std)
        return dist.log_prob(action).sum(dim=1), self.critic(x), dist.entropy().sum(dim=1)

# --- THE FRAMEWORK ---
class Benchmark:
    def __init__(self):
        self.results = {}
        
    def run(self, name, episodes=50):
        print(f"\n--- Starting {name} ---")
        
        env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
        env = SimplifyObs(env)
        
        # Pick the agent
        if name == "My_PPO_Agent":
            agent = SmartAgent().to(device)
            optimizer = optim.Adam(agent.parameters(), lr=1e-3)
        else:
            agent = RandomAgent(env)
            optimizer = None
        
        scores = []
        
        for ep in range(episodes):
            state, _ = env.reset()
            score = 0
            
            # memory buffers
            states, actions, logprobs, rewards, dones = [], [], [], [], []
            
            # Run the episode (capped at 1000 steps to be faster)
            for _ in range(1000): 
                if name == "Random_Baseline":
                    action, _ = agent.get_action(None)
                    real_action = action
                    state_t = torch.zeros(1)
                else:
                    state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                    action, logprob = agent.get_action(state_t)
                    # Clip to make sure gas/brake are valid
                    real_action = np.clip(action.cpu().numpy().flatten(), [-1, 0, 0], [1, 1, 1])

                next_state, reward, term, trunc, _ = env.step(real_action)
                done = term or trunc
                
                # Store data if we are training
                if name == "My_PPO_Agent":
                    states.append(state_t)
                    actions.append(action)
                    logprobs.append(logprob)
                    rewards.append(reward)
                    dones.append(done)
                
                state = next_state
                score += reward
                if done: break
            
            # Update the PPO agent (The learning part)
            if name == "My_PPO_Agent" and len(states) > 0:
                # Calculate returns
                R = 0
                disc_rewards = []
                for r, d in zip(reversed(rewards), reversed(dones)):
                    if d: R = 0
                    R = r + (0.99 * R)
                    disc_rewards.insert(0, R)
                rewards_t = torch.tensor(disc_rewards, dtype=torch.float32).to(device)
                rewards_t = (rewards_t - rewards_t.mean()) / (rewards_t.std() + 1e-7)
                
                # Stack everything properly using cat
                old_states = torch.cat(states).detach()
                old_actions = torch.cat(actions).detach()
                old_logprobs = torch.cat(logprobs).detach()
                
                # PPO update loop
                for _ in range(4):
                    new_logs, vals, ent = agent.evaluate(old_states, old_actions)
                    ratio = torch.exp(new_logs - old_logprobs)
                    adv = rewards_t - vals.squeeze()
                    
                    # The "Clip" math
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * adv
                    loss = -torch.min(surr1, surr2).mean() + 0.5 * nn.MSELoss()(vals.squeeze(), rewards_t)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            scores.append(score)
            if ep % 10 == 0:
                print(f"Episode {ep}: Score {score:.1f}")
                
        self.results[name] = scores
        env.close()

    def plot(self):
        print("\nCreating comparison graph...")
        plt.figure(figsize=(10, 6))
        
        for name, data in self.results.items():
            # smooth the lines a bit so they aren't too jagged
            smoothed = [np.mean(data[max(0, i-5):i+1]) for i in range(len(data))]
            plt.plot(smoothed, label=name)
            
        plt.title("Comparison: Random vs My Agent")
        plt.xlabel("Episode")
        plt.ylabel("Score")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("final_benchmark.png")
        print("Done! Saved as final_benchmark.png")

if __name__ == "__main__":
    b = Benchmark()
    
    # 1. Run the random one to see how bad it is
    b.run("Random_Baseline", episodes=30)
    
    # 2. Run my actual agent
    b.run("My_PPO_Agent", episodes=50)
    
    # 3. Make the graph
    b.plot()