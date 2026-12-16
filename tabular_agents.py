# tabular_agents.py
# Q-Learning with a Q-table (lectures 16-17).
import numpy as np

# The table needs a small number of states, so we describe the situation by:
#   cars waiting on the North-South road (0..20, 20 = "20 or more")
#   cars waiting on the East-West road   (0..20)
#   which direction is green now         (0 or 1)
# -> 21 x 21 x 2 = 882 states
CAP = 20


def discretize(obs, max_queue=20):
    """Observation (4 normalized queues + phase) -> one integer state index."""
    obs = np.asarray(obs)
    q = np.rint(obs[:4] * max_queue).astype(int)
    ns = min(q[0] + q[1], CAP)
    ew = min(q[2] + q[3], CAP)
    return (ns * (CAP + 1) + ew) * 2 + int(obs[4])


class TabularAgent:
    """Shared parts: Q-table, epsilon-greedy, save/load."""

    def __init__(self, action_dim=2, alpha=0.1, gamma=0.9,
                 eps_start=1.0, eps_end=0.05, eps_decay=20000, max_queue=20, seed=0):
        self.n_states = (CAP + 1) ** 2 * 2           # 882 states
        self.action_dim = action_dim
        self.Q = np.zeros((self.n_states, action_dim))
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.max_queue = max_queue
        self.steps = 0
        self.rng = np.random.default_rng(seed)

    def state(self, obs):
        return discretize(obs, self.max_queue)

    def epsilon(self):
        # same exponential decay as the DQN agent
        return self.eps_end + (self.eps_start - self.eps_end) * np.exp(-self.steps / self.eps_decay)

    def select_action(self, obs):
        eps = self.epsilon()
        self.steps += 1
        if self.rng.random() < eps:
            return int(self.rng.integers(self.action_dim))
        return self.greedy(obs)

    def greedy(self, obs):
        q = self.Q[self.state(obs)]
        best = np.flatnonzero(q == q.max())
        return int(self.rng.choice(best))           # break ties at random

    def save(self, path):
        np.save(path, self.Q)

    def load(self, path):
        self.Q = np.load(path)


class QLearningAgent(TabularAgent):
    """Off-policy TD control: learns from the BEST next action."""

    def update(self, obs, a, r, next_obs, done):
        s, ns = self.state(obs), self.state(next_obs)
        target = r if done else r + self.gamma * self.Q[ns].max()
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
