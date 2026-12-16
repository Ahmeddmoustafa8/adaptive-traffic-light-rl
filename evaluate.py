# evaluate.py
# Tests the trained DQN, Q-Learning and REINFORCE agents (plus 3 simple baselines)
# on the same unseen traffic and compares them.
#   python evaluate.py
import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from env import TrafficLightEnv
from agent import DQNAgent
from tabular_agents import QLearningAgent
from reinforce_agent import REINFORCEAgent
from config import ENV_CONFIG, TRAIN_SEEDS, TEST_SEED, TEST_EPISODES, RESULTS_DIR, EPISODES, STATE_DIM, ACTION_DIM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

NAMES = {"dqn": "DQN", "qlearning": "Q-Learning", "reinforce": "REINFORCE"}
COLORS = {"DQN": "#4C72B0", "Q-Learning": "#55A868", "REINFORCE": "#DD8452",
          "Longest-queue rule": "#8172B2", "Fixed-time (2 steps)": "#937860", "Random": "#8C8C8C"}


# ---------------------------------------------------------------- policies
def load_policy(algo, seed):
    """Return a function obs -> action that always picks the best action (no exploration)."""
    path = os.path.join(RESULTS_DIR, "models", f"{algo}_seed{seed}")
    if algo == "dqn":
        agent = DQNAgent(STATE_DIM, ACTION_DIM, device="cpu")
        agent.load(path + ".pth")
        agent.online.eval()

        def act(obs, t):
            with torch.no_grad():
                q = agent.online(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
            return int(q.argmax().item())
        return act
    if algo == "reinforce":
        agent = REINFORCEAgent(STATE_DIM, ACTION_DIM)
        agent.load(path + ".pth")
        agent.policy.eval()
        return lambda obs, t: agent.greedy(obs)          # most probable action
    agent = QLearningAgent(seed=seed)
    agent.load(path + ".npy")
    return lambda obs, t: agent.greedy(obs)


def baseline_policies():
    rng = np.random.default_rng(0)
    return {
        "Random": lambda obs, t: int(rng.integers(2)),
        "Fixed-time (2 steps)": lambda obs, t: (t // 2) % 2,       # classic timer: swap every 2 steps
        "Longest-queue rule": lambda obs, t: int(obs[2] + obs[3] > obs[0] + obs[1]),
    }


# ---------------------------------------------------------------- evaluation
def evaluate(policy, episodes=TEST_EPISODES, seed=TEST_SEED, keep_trace=False):
    """Every policy sees exactly the same arriving cars (same seed)."""
    env = TrafficLightEnv(**ENV_CONFIG, seed=seed)
    rows, trace = [], None
    for ep in range(episodes):
        s = env.reset()
        R = queue_sum = passed = switches = arrivals = 0.0
        q_trace = []
        for t in range(ENV_CONFIG["episode_length"]):
            s, r, done, info = env.step(policy(s, t))
            R += r
            queue_sum += info["total_queue"]
            passed += info["passed"]
            switches += info["switched"]
            arrivals += info["arrivals"]
            q_trace.append(info["total_queue"])
            if done:
                break
        rows.append({
            "reward": R,
            "avg_queue": queue_sum / (t + 1),            # cars waiting at a typical moment
            "avg_wait": queue_sum / max(arrivals, 1),    # steps an average car waits (Little's law)
            "throughput": passed,                        # cars served in the episode
            "switches": switches,
        })
        if keep_trace and ep == 0:
            trace = q_trace
    return pd.DataFrame(rows), trace


def episodes_to_converge(rewards, window=20, tol=0.05):
    """First episode where the moving average gets within 5% of the final level."""
    ma = pd.Series(rewards).rolling(window).mean().to_numpy()
    final = np.mean(rewards[-100:])
    ok = np.where(ma >= final * (1 + tol))[0]   # rewards are negative: 5% worse than final
    return int(ok[0]) + 1 if len(ok) else len(rewards)


def main():
    times = json.load(open(os.path.join(RESULTS_DIR, "train_times.json")))

    per_seed, episode_rewards, traces = [], {}, {}
    for algo, name in NAMES.items():
        episode_rewards[name] = []
        for seed in TRAIN_SEEDS:
            df, tr = evaluate(load_policy(algo, seed), keep_trace=(seed == TRAIN_SEEDS[0]))
            if tr is not None:
                traces[name] = tr
            train_r = np.load(os.path.join(RESULTS_DIR, f"train_rewards_{algo}_seed{seed}.npy"))
            per_seed.append({"Method": name, "seed": seed, **df.mean().to_dict(),
                             "converge_ep": episodes_to_converge(train_r),
                             "train_time_s": times[f"{algo}_seed{seed}"]})
            episode_rewards[name] += df["reward"].tolist()

    for name, pol in baseline_policies().items():
        df, tr = evaluate(pol, keep_trace=True)
        traces[name] = tr
        per_seed.append({"Method": name, "seed": "-", **df.mean().to_dict(),
                         "converge_ep": np.nan, "train_time_s": 0.0})
        episode_rewards[name] = df["reward"].tolist()

    per_seed = pd.DataFrame(per_seed)
    per_seed.to_csv(os.path.join(RESULTS_DIR, "results_per_seed.csv"), index=False)

    cols = ["reward", "avg_queue", "avg_wait", "throughput", "switches", "converge_ep", "train_time_s"]
    order = list(NAMES.values()) + list(baseline_policies().keys())
    summary = per_seed.groupby("Method")[cols].agg(["mean", "std"]).reindex(order)
    summary.to_csv(os.path.join(RESULTS_DIR, "summary.csv"))

    pretty = pd.DataFrame(index=order)
    pretty["Test reward"] = [f"{summary.loc[m, ('reward','mean')]:.1f} ± {np.nan_to_num(summary.loc[m, ('reward','std')]):.1f}" for m in order]
    pretty["Avg queue (cars)"] = summary[("avg_queue", "mean")].round(3)
    pretty["Avg wait (steps/car)"] = summary[("avg_wait", "mean")].round(3)
    pretty["Throughput (cars/ep)"] = summary[("throughput", "mean")].round(1)
    pretty["Switches / ep"] = summary[("switches", "mean")].round(1)
    pretty["Episodes to converge"] = summary[("converge_ep", "mean")].round(0)
    pretty["Train time (s)"] = summary[("train_time_s", "mean")].round(1)
    pretty.to_csv(os.path.join(RESULTS_DIR, "summary_pretty.csv"))
    print(pretty.to_string())

    make_figures(per_seed, episode_rewards, traces, order)


# ---------------------------------------------------------------- figures
def make_figures(per_seed, episode_rewards, traces, order):
    # 1) learning curves (mean of 3 seeds, shaded = min..max over seeds)
    plt.figure(figsize=(11, 5))
    for algo, name in NAMES.items():
        curves = np.array([pd.Series(np.load(os.path.join(RESULTS_DIR, f"train_rewards_{algo}_seed{s}.npy")))
                           .rolling(20, min_periods=1).mean() for s in TRAIN_SEEDS])
        x = np.arange(1, curves.shape[1] + 1)
        plt.plot(x, curves.mean(0), color=COLORS[name], label=name, lw=2)
        plt.fill_between(x, curves.min(0), curves.max(0), color=COLORS[name], alpha=.15)
    for b in ["Longest-queue rule", "Random"]:
        v = per_seed[per_seed.Method == b]["reward"].iloc[0]
        plt.axhline(v, color=COLORS[b], ls="--", lw=1.2, label=f"{b} (test)")
    plt.title("Training curves (20-episode moving average, 3 seeds)")
    plt.xlabel("Episode"); plt.ylabel("Episode reward (higher is better)")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_learning_curves.png"), dpi=150); plt.close()

    # 2) test reward per method (mean ± std over seeds)
    g = per_seed.groupby("Method")["reward"]
    m, s = g.mean().reindex(order), g.std().reindex(order).fillna(0)
    plt.figure(figsize=(10, 4.5))
    plt.bar(order, m, yerr=s, capsize=5, color=[COLORS[o] for o in order])
    for i, v in enumerate(m):
        plt.text(i, v / 2, f"{v:.0f}", ha="center", va="center", color="white", fontweight="bold")
    plt.title("Test reward per episode (50 unseen episodes; error bar = std over 3 seeds)")
    plt.ylabel("Reward (higher is better)"); plt.xticks(rotation=15); plt.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "2_test_reward_bar.png"), dpi=150); plt.close()

    # 3) distribution of test-episode rewards
    plt.figure(figsize=(10, 4.5))
    plt.boxplot([episode_rewards[o] for o in order], tick_labels=order, showfliers=True)
    plt.title("Distribution of test-episode rewards"); plt.ylabel("Reward")
    plt.xticks(rotation=15); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_test_reward_box.png"), dpi=150); plt.close()

    # 4) waiting time and number of switches
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for a, col, title in [(ax[0], "avg_wait", "Average wait per car (steps)"),
                          (ax[1], "switches", "Light switches per episode")]:
        v = per_seed.groupby("Method")[col].mean().reindex(order)
        a.bar(order, v, color=[COLORS[o] for o in order]); a.set_title(title)
        a.tick_params(axis="x", rotation=25); a.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "4_wait_switches.png"), dpi=150); plt.close()

    # 5) cars waiting during one test episode
    plt.figure(figsize=(11, 4.5))
    for o in order:
        plt.plot(traces[o], label=o, color=COLORS[o], lw=1.3 if o in NAMES.values() else 1, alpha=.9)
    plt.title("Cars waiting at the intersection during one test episode")
    plt.xlabel("Time step"); plt.ylabel("Total cars waiting"); plt.legend(ncol=3)
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_queue_trace.png"), dpi=150); plt.close()

    # 6) learned policy: which direction gets green for each queue situation
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    qmax = 6
    for a, (algo, name) in zip(axes, NAMES.items()):
        pol = load_policy(algo, TRAIN_SEEDS[0])
        grid = np.zeros((qmax + 1, qmax + 1))
        for ns in range(qmax + 1):
            for ew in range(qmax + 1):
                q = np.array([ns, ns, ew, ew]) / ENV_CONFIG["max_queue"]
                obs = np.append(q, 0).astype(np.float32)        # light is currently North-South green
                grid[ns, ew] = np.mean([pol(obs, 0) for _ in range(5)])
        a.imshow(grid, origin="lower", cmap="coolwarm", vmin=0, vmax=1)
        a.set_title(f"{name}: red = switch to East-West")
        a.set_xlabel("Cars per East-West lane"); a.set_ylabel("Cars per North-South lane")
        a.plot([0, qmax], [0, qmax], "k--", lw=1)
    fig.suptitle("Learned policy while North-South is green (blue = keep, red = switch; pale = undecided)")
    plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig(os.path.join(FIG_DIR, "6_policy_maps.png"), dpi=150); plt.close()
    print("Figures saved in", FIG_DIR)


if __name__ == "__main__":
    main()
