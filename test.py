# test.py (PRO DASHBOARD VERSION)
import os
import numpy as np
import torch
import json
import matplotlib.pyplot as plt
from env import TrafficLightEnv
from agent import DQNAgent
from config import ENV_CONFIG, STATE_DIM, ACTION_DIM, TEST_SEED

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def greedy(agent, state):
    s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        q = agent.online(s)
    return int(q.argmax().item())

def test(model="dashboard_train/dqn_checkpoint.pth", episodes=40):
    save_dir = os.path.join(SCRIPT_DIR, "dashboard_test")
    os.makedirs(save_dir, exist_ok=True)

    env = TrafficLightEnv(**ENV_CONFIG, seed=TEST_SEED)

    agent = DQNAgent(STATE_DIM, ACTION_DIM, device="cpu")
    agent.load(model)

    rewards = []

    for ep in range(episodes):
        s = env.reset()
        ep_r = 0
        done = False
        while not done:
            a = greedy(agent, s)
            s, r, done, _ = env.step(a)
            ep_r += r
        rewards.append(ep_r)

    avg_r = np.mean(rewards)

    # --- Create beautiful graph ---
    plt.figure(figsize=(12, 5))
    plt.plot(rewards, marker="o", linewidth=2, color="royalblue")
    plt.title("Test Reward Curve (Greedy Evaluation)", fontsize=15)
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "test_reward_curve.png"))
    plt.close()


    with open(os.path.join(save_dir, "test_summary.json"), "w") as f:
        json.dump({
            "episodes": episodes,
            "avg_reward": float(avg_r),
            "max_reward": float(max(rewards)),
            "min_reward": float(min(rewards))
        }, f, indent=4)

    print("\n===== TEST RESULTS =====")
    print("Average Reward:", avg_r)
    print("Dashboard saved at:", save_dir)
    print("=========================\n")

    return avg_r

if __name__ == "__main__":
    test()
