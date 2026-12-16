# env.py
import numpy as np


class TrafficLightEnv:
    """
    A 4-way intersection controlled by one traffic light.

    Lanes: 0 = North, 1 = South, 2 = East, 3 = West
    Actions (which direction gets the green light):
        0 -> North-South green (lanes 0 and 1 can move)
        1 -> East-West green   (lanes 2 and 3 can move)

    State: the queue length of each lane, normalized to [0, 1],
           plus the current light phase (0 = NS green, 1 = EW green).
           The phase is needed to know whether an action means "keep" or "switch".
    Reward: minus the total number of waiting cars,
            minus an extra penalty every time the light changes phase.
    """

    def __init__(self, max_queue=20, arrival_rates=(0.35,) * 4, pass_rate=2,
                 switch_penalty=0.05, episode_length=200, seed=None):
        self.max_queue = max_queue
        self.arrival_rates = np.array(arrival_rates, dtype=np.float64)  # P(new car) per lane per step
        self.pass_rate = pass_rate              # max cars that leave a green lane per step
        self.switch_penalty = switch_penalty
        self.episode_length = episode_length
        self.rng = np.random.default_rng(seed)

        self.n_lanes = 4
        self.state_dim = 5
        self.action_dim = 2
        self.green_lanes = {0: [0, 1], 1: [2, 3]}

        self.reset()

    def reset(self):
        self.queues = np.zeros(self.n_lanes, dtype=np.int64)
        self.phase = 0      # light starts North-South green
        self.t = 0
        return self._get_obs()

    def step(self, action):
        action = int(action)
        assert action in (0, 1), "action must be 0 (NS green) or 1 (EW green)"

        # 1) new cars arrive (each lane: one car with probability arrival_rate)
        arrivals = (self.rng.random(self.n_lanes) < self.arrival_rates).astype(np.int64)
        self.queues = np.minimum(self.queues + arrivals, self.max_queue)

        # 2) switching the light costs a penalty
        switched = action != self.phase
        self.phase = action

        # 3) cars in the green lanes leave the intersection
        passed = 0
        for lane in self.green_lanes[action]:
            leaving = min(self.queues[lane], self.pass_rate)
            self.queues[lane] -= leaving
            passed += leaving

        # 4) reward: fewer waiting cars = better
        reward = -float(self.queues.sum())
        if switched:
            reward -= self.switch_penalty

        self.t += 1
        done = self.t >= self.episode_length

        info = {
            "total_queue": int(self.queues.sum()),
            "switched": bool(switched),
            "passed": int(passed),
            "arrivals": int(arrivals.sum()),
        }
        return self._get_obs(), float(reward), done, info

    def _get_obs(self):
        # normalize queue lengths to [0, 1] for stable learning, then add the phase
        return np.append(self.queues / self.max_queue, self.phase).astype(np.float32)
