# train_all.py
# Trains DQN, Q-Learning and REINFORCE on the same environment and seeds.
#   python train_all.py                    -> all three algorithms, all seeds
#   python train_all.py --algo reinforce   -> one algorithm
import argparse
import os
import json
import time
import numpy as np

from env import TrafficLightEnv
from agent import DQNAgent
from tabular_agents import QLearningAgent
from reinforce_agent import REINFORCEAgent
from utils import set_seed, mkdir
from config import ENV_CONFIG, EPISODES, TRAIN_SEEDS, RESULTS_DIR, STATE_DIM, ACTION_DIM, GAMMA

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

ALGOS = ["dqn", "qlearning", "reinforce"]


def make_agent(algo, seed, device="cpu"):
    if algo == "dqn":
        return DQNAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM, device=device, lr=1e-3, gamma=GAMMA,
                        batch_size=64, buffer_capacity=70000, target_update=1000,
                        eps_start=1.0, eps_end=0.05, eps_decay=20000)
    if algo == "qlearning":
        return QLearningAgent(alpha=0.1, gamma=GAMMA, eps_decay=20000, seed=seed)
    if algo == "reinforce":
        return REINFORCEAgent(state_dim=STATE_DIM, action_dim=ACTION_DIM, lr=1e-3, gamma=GAMMA, device=device)
    raise ValueError(algo)


def run_episode(env, agent, algo):
    """One training episode. Returns the total reward."""
    s = env.reset()
    total_r, done = 0.0, False
    if algo == "reinforce":
        # Monte Carlo: play the whole episode, then update once
        while not done:
            a = agent.select_action(s)
            s, r, done, _ = env.step(a)
            agent.store_reward(r)
            total_r += r
        agent.finish_episode()
        return total_r

    a = agent.select_action(s)
    while not done:
        ns, r, done, _ = env.step(a)
        total_r += r
        if algo == "dqn":
            agent.store(s, a, r, ns, float(done))
            agent.update()
            na = agent.select_action(ns) if not done else None
        else:  # qlearning
            agent.update(s, a, r, ns, done)
            na = agent.select_action(ns) if not done else None
        s, a = ns, na
    return total_r


def train(algo, seed, episodes=EPISODES, device="cpu", verbose=True):
    set_seed(seed)
    env = TrafficLightEnv(**ENV_CONFIG, seed=seed)
    agent = make_agent(algo, seed, device)

    rewards = []
    t0 = time.time()
    for ep in range(1, episodes + 1):
        rewards.append(run_episode(env, agent, algo))
        if verbose and ep % 100 == 0:
            print(f"[{algo} seed {seed}] Ep {ep}/{episodes} | Avg R (last 100): {np.mean(rewards[-100:]):.2f}")
    train_time = time.time() - t0

    out = os.path.join(RESULTS_DIR, "models")
    mkdir(out)
    ext = "npy" if algo == "qlearning" else "pth"
    agent.save(os.path.join(out, f"{algo}_seed{seed}.{ext}"))
    np.save(os.path.join(RESULTS_DIR, f"train_rewards_{algo}_seed{seed}.npy"), np.array(rewards))
    return rewards, train_time


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=ALGOS + ["all"], default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    p.add_argument("--episodes", type=int, default=EPISODES)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    mkdir(RESULTS_DIR)
    times_file = os.path.join(RESULTS_DIR, "train_times.json")
    times = json.load(open(times_file)) if os.path.exists(times_file) else {}

    for algo in (ALGOS if args.algo == "all" else [args.algo]):
        for seed in args.seeds:
            _, t = train(algo, seed, args.episodes, args.device)
            times[f"{algo}_seed{seed}"] = t
            print(f"==> {algo} seed {seed} done in {t:.1f} s")
            json.dump(times, open(times_file, "w"), indent=2)
    print("Training finished. Results in", RESULTS_DIR)
