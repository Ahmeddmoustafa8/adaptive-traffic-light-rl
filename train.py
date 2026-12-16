# train.py (IMPROVED RL TRAINING) - DQN only, with its own dashboard.
# To train and compare all three algorithms use train_all.py + evaluate.py
import argparse
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from env import TrafficLightEnv
from agent import DQNAgent
from utils import set_seed, mkdir
from config import ENV_CONFIG, EPISODES, STATE_DIM, ACTION_DIM, GAMMA
import torch

# FORCE WORKING DIRECTORY
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def save_train_dashboard(rewards, save_dir):
    mkdir(save_dir)

    plt.figure(figsize=(12,5))
    plt.plot(rewards, linewidth=1.5)
    plt.title("Training Reward Curve")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "reward_curve.png"))
    plt.close()

    summary = {
        "Final Reward": float(rewards[-1]),
        "Avg Last 10": float(np.mean(rewards[-10:])),
        "Avg Last 50": float(np.mean(rewards[-50:])),
        "Max Reward": float(np.max(rewards)),
        "Min Reward": float(np.min(rewards))
    }
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)


def train(args):
    set_seed(args.seed)

    env = TrafficLightEnv(**ENV_CONFIG, seed=args.seed)

    agent = DQNAgent(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        device=args.device,
        lr=1e-3,
        gamma=GAMMA,
        batch_size=64,
        buffer_capacity=70000,
        target_update=1000,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=20000
    )

    save_dir = os.path.join(SCRIPT_DIR, "dashboard_train")
    mkdir(save_dir)

    rewards = []

    for ep in range(1, args.episodes+1):
        s = env.reset()
        total_r = 0

        done = False
        while not done:
            a = agent.select_action(s)
            ns, r, done, _ = env.step(a)
            agent.store(s, a, r, ns, float(done))
            agent.update()
            s = ns
            total_r += r

        rewards.append(total_r)

        if ep % 20 == 0:
            print(f"Ep {ep}/{args.episodes} | Avg R (20): {np.mean(rewards[-20:]):.2f}")

    agent.save(os.path.join(save_dir, "dqn_checkpoint.pth"))
    save_train_dashboard(rewards, save_dir)

    print("Training completed, dashboard saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    train(args)
