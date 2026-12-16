# reinforce_agent.py
# Monte Carlo Policy Gradient (REINFORCE), as in lecture 18.
# The network outputs the PROBABILITY of each action. During training the
# action is sampled from these probabilities; after each episode the
# returns G_t are computed backward and the policy is updated by gradient ascent.
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return torch.softmax(self.layers(x), dim=-1)   # pi(a | s)


class REINFORCEAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.9, device="cpu"):
        self.device = device
        self.gamma = gamma
        self.policy = PolicyNetwork(state_dim, action_dim).to(device)
        self.optim = optim.Adam(self.policy.parameters(), lr=lr)
        self.log_probs, self.rewards = [], []          # memory of the current episode

    # ---- step 2 of the algorithm: generate an episode by SAMPLING actions
    def select_action(self, state):
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        probs = self.policy(s)
        dist = torch.distributions.Categorical(probs)
        a = dist.sample()
        self.log_probs.append(dist.log_prob(a))
        return int(a.item())

    def store_reward(self, r):
        self.rewards.append(r)

    # ---- steps 3-5: returns, policy gradient, gradient ascent (once per episode)
    def finish_episode(self):
        returns, G = [], 0.0
        for r in reversed(self.rewards):               # G_t = r_t + gamma * G_{t+1}
            G = r + self.gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        # standardize the returns (a common baseline that reduces variance)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        log_probs = torch.cat(self.log_probs)
        loss = -(log_probs * returns).sum()            # minimizing -J = gradient ascent on J

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()
        self.log_probs, self.rewards = [], []
        return loss.item()

    # ---- testing: take the most probable action
    def greedy(self, state):
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.policy(s).argmax().item())

    def save(self, path):
        torch.save(self.policy.state_dict(), path)

    def load(self, path):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
