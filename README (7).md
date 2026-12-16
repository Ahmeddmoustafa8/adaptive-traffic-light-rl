# Adaptive traffic light control with reinforcement learning

A simulated four-way junction where an RL agent decides which road gets the green light, solved three ways — Q-Learning, DQN and REINFORCE — and compared against each other and against fixed-time control.

**Team project** for the Advanced Machine Learning course at New Ismailia National University.

**My part: the Q-Learning controller** (`tabular_agents.py`) and the Q-Learning section of the report. The DQN and REINFORCE implementations are my teammates' work; they are included here so the comparison can be reproduced, and the results below are the team's.

## Team

Under the supervision of Dr. Doaa Gamal and Eng. Gehan Gamal.

| Student | Algorithm | Owned |
| --- | --- | --- |
| Ahmed Moustafa Hassan Ibrahim | Q-Learning | `tabular_agents.py`, report section |
| Mohamed Moustafa Ibrahim | Q-Learning | `tabular_agents.py`, report section |
| Yehia Mahmoud Ali | DQN | `agent.py`, `train.py`, `test.py`, report section |
| Mohamed Gamal Ali Ismail | DQN | same |
| Youssef Ahmed Mohamed El-Sebaei | REINFORCE | `reinforce_agent.py`, report section |
| Ahmed Hussein Ahmed | REINFORCE | same |

Shared work: `env.py`, `config.py`, `evaluate.py`, the comparison and the conclusion.

## The problem

Four lanes at one junction: North and South are the busy main road (a car arrives in each lane with probability 0.45 per step), East and West are the quieter side road (0.25). One light controls the whole junction.

- **State (5 values):** the queue length of each lane divided by the 20-car capacity, plus the current phase (0 = North–South green, 1 = East–West green).
- **Actions (2):** give green to North–South, or to East–West. Choosing the road that is not currently green is a switch.
- **Reward:** minus the total number of waiting cars, minus a penalty of 2 every time the light changes.
- **Episode:** 200 steps. Each step a car may arrive per lane, the light is set, and one car leaves each green lane.

## The three algorithms

**Q-Learning (tabular).** The 5-value state is discretised into one integer: cars waiting on North–South capped at 20, cars on East–West capped at 20, and the phase → 21 × 21 × 2 = **882 rows**. α = 0.1, γ = 0.9, ε decays from 1.0 to 0.05 over 20,000 steps, ties broken at random. Update is the off-policy TD rule using the best next action.

**DQN.** 5 → 64 → 64 → 2 network, replay buffer of 50,000 transitions, target network updated every 1,000 steps, ε decayed the same way.

**REINFORCE.** 5 → 64 → 64 → 2 policy network sampling actions from its own probabilities, updated with Monte Carlo returns after each episode.

Training: 800 episodes × 3 seeds (42, 7, 123) for every algorithm, then evaluation on unseen traffic (test seed 2026, 50 episodes).

## Results

Test-set results from `results/summary_pretty.csv` (mean ± spread over the three seeds):

| Controller | Test reward | Avg queue (cars) | Avg wait (steps/car) | Throughput (cars/ep) | Switches/ep | Episodes to converge | Train time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DQN | −533.8 ± 4.7 | 2.034 | 1.443 | 279.0 | 63.5 | 224 | 231 |
| Q-Learning | −551.7 ± 25.5 | 2.081 | 1.476 | 279.0 | 67.7 | 248 | 6 |
| REINFORCE | −577.7 ± 38.6 | 2.318 | 1.646 | 278.7 | 57.1 | 592 | 86 |
| Longest-queue rule | −553.0 | 1.567 | 1.111 | 279.5 | 119.8 | – | – |
| Fixed-time (2 steps) | −1045.4 | 4.237 | 2.993 | 276.0 | 99.0 | – | – |
| Random | −1550.1 | 6.741 | 4.784 | 272.7 | 101.0 | – | – |

What the numbers actually say:

- All three learned controllers beat the fixed timer by roughly 45–49% on reward.
- DQN had the best and most stable reward (−533.8 with a small spread).
- Q-Learning came within about 3% of DQN's reward and trained in 6 seconds instead of 231 — about 38× faster.
- REINFORCE was the weakest of the three and needed about 2.5× more episodes to converge, but produced the calmest policy (fewest switches).
- The simple longest-queue rule matched Q-Learning's reward with more switching, which is a fair reminder that a hand-written rule is a strong baseline on a problem this small.

## Files

| File | What it does |
| --- | --- |
| `env.py` | The junction environment (`TrafficLightEnv`) |
| `config.py` | Shared settings: traffic, episodes, seeds, γ |
| `tabular_agents.py` | Q-Learning with a Q-table (my part) |
| `agent.py` | DQN: Q-network, replay buffer, target network |
| `reinforce_agent.py` | REINFORCE policy network with Monte Carlo returns |
| `train_all.py` | Trains all three algorithms on three seeds |
| `evaluate.py` | Tests the agents and three baselines, builds the comparison table and figures |
| `train.py` / `test.py` | Original DQN-only training and test scripts |
| `utils.py` | Seeding and folder helpers |
| `RL_Traffic_Project.ipynb` | Colab notebook that writes every file and runs everything |
| `traffic_signal_rl_lab.html` | Self-contained interactive lab: watch the trained agents drive the junction, inspect the Q-table, play against them |
| `RL_Traffic_Light_Report.pdf` | The team's written report |
| `results_summary.csv`, `results_per_seed.csv`, `train_times.json` | Measured results behind the table above |
| `fig1`–`fig6` `.png` | Learning curves, reward bars and boxes, wait/switch plots, queue traces, policy maps |
| `qlearning_seed42.npy`, `qlearning_seed7.npy`, `qlearning_seed123.npy` | The trained Q-tables from the three seeds |

## How to run

```bash
pip install torch numpy pandas matplotlib
python train_all.py      # all three algorithms, three seeds each
python evaluate.py       # comparison table + figures
python train_all.py --algo qlearning   # one algorithm only
```

The Colab notebook does the same thing in one go: each code cell writes one file with `%%writefile`, the last cells train and compare.

## Notes and limits

- The environment is a simplification: no turning lanes, no pedestrian phases, no coordination between junctions, and arrivals are independent per lane.
- Rewards are negative sums, so "better" means "less negative"; reward values are not comparable to anything outside this setup.
- The DQN and REINFORCE `.pth` weights from the run are not in the repository; the Q-tables are.
- Everything here ran on CPU in a few minutes per seed; no GPU numbers are claimed.

---

**بالعربي:** مشروع جماعي لمادة Advanced Machine Learning، وفكرته إن إشارة مرور على تقاطع بأربع حارات (طريق رئيسي شمال-جنوب مزدحم وطريق فرعي شرق-غرب أهدى) بتتدار بالتعلم المعزز بدل التوقيت الثابت. البيئة من صنع الفريق: الحالة 5 قيم (طول طابور كل حارة مقسوم على 20 + وضع الإشارة الحالي)، والأكشن اتنين (مين ياخد الأخضر)، والمكافأة سالب عدد العربيات المستنية ناقص 2 لكل تغيير إشارة. المشروع بيقارن ثلاث خوارزميات: Q-Learning بجدول (882 حالة)، وDQN، وREINFORCE، كل واحدة على 800 حلقة و3 بذور. **الجزء الخاص بيا هو Q-Learning** (ملف `tabular_agents.py` وقسمه في التقرير)، أما DQN وREINFORCE فشغل زمايلي في الفريق وموجودين في الريبو عشان المقارنة تكون قابلة للتكرار. النتايج: DQN أفضل مكافأة (−533.8)، وبعده Q-Learning (−551.7) اللي اتدرب في 6 ثواني بس مقابل 231 ثانية لـ DQN، وREINFORCE أضعفهم (−577.7). التلاتة كلهم أحسن من التوقيت الثابت بحوالي 45–49%.
