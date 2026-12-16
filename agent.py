
# agent.py
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np

class QNetwork(nn.Module):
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
        return self.layers(x)

class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.capacity = capacity
        self.ptr = 0
        self.full = False
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)

    def store(self, s, a, r, ns, d):
        self.states[self.ptr] = s
        self.actions[self.ptr] = a
        self.rewards[self.ptr] = r
        self.next_states[self.ptr] = ns
        self.dones[self.ptr] = d

        self.ptr += 1
        if self.ptr >= self.capacity:
            self.ptr = 0
            self.full = True

    def sample(self, batch_size):
        max_index = self.capacity if self.full else self.ptr
        ind = np.random.randint(0, max_index, size=batch_size)
        return (
            torch.tensor(self.states[ind]),
            torch.tensor(self.actions[ind]),
            torch.tensor(self.rewards[ind]),
            torch.tensor(self.next_states[ind]),
            torch.tensor(self.dones[ind])
        )

class DQNAgent:
    def __init__(self, state_dim, action_dim, device="cpu",
                 lr=1e-3, gamma=0.99, batch_size=64,
                 buffer_capacity=50000, target_update=1000,
                 eps_start=1.0, eps_end=0.05, eps_decay=15000):

        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.action_dim = action_dim

        self.online = QNetwork(state_dim, action_dim).to(device)
        self.target = QNetwork(state_dim, action_dim).to(device)
        self.target.load_state_dict(self.online.state_dict())

        self.optim = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity, state_dim)

        self.steps = 0
        self.target_update = target_update

        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

    def select_action(self, state):
        eps = self.eps_end + (self.eps_start - self.eps_end) * \
              np.exp(-1.0 * self.steps / self.eps_decay)

        self.steps += 1

        if random.random() < eps:
            return np.random.randint(self.action_dim)

        s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
        q = self.online(s)
        return q.argmax().item()

    def store(self, s, a, r, ns, d):
        self.buffer.store(s, a, r, ns, d)

    def update(self):
        if self.buffer.ptr < self.batch_size and not self.buffer.full:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        s = s.to(self.device)
        a = a.to(self.device)
        r = r.to(self.device)
        ns = ns.to(self.device)
        d = d.to(self.device)

        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze()

        with torch.no_grad():
            q_next = self.target(ns).max(dim=1)[0]
            target = r + (1 - d) * self.gamma * q_next

        loss = (q - target) ** 2
        loss = loss.mean()

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        if self.steps % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.online.state_dict())
