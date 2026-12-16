# config.py
# One place for every setting, so all three algorithms are trained and tested
# on exactly the same problem.

# Main road (North-South) is busier than the side road (East-West),
# like a real junction. This is what makes a fixed timer inefficient.
ENV_CONFIG = dict(
    max_queue=20,                          # a lane holds at most 20 cars
    arrival_rates=(0.45, 0.45, 0.25, 0.25),  # chance of a new car per lane per step (N, S, E, W)
    pass_rate=1,                           # cars that leave a green lane per step
    switch_penalty=2.0,                    # cost of changing the light (lost time while it turns)
    episode_length=200,                    # steps per episode
)
STATE_DIM = 5                              # 4 queue lengths + current light phase
ACTION_DIM = 2
GAMMA = 0.9                                # same discount factor for all three algorithms

EPISODES = 800                # training episodes for every algorithm
TRAIN_SEEDS = [42, 7, 123]    # each algorithm is trained 3 times
TEST_SEED = 2026              # unseen traffic used for the final test
TEST_EPISODES = 50

RESULTS_DIR = "results"
