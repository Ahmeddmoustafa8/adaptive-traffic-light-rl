# utils.py
import random
import numpy as np
import torch
import os

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def mkdir(path):
    os.makedirs(path, exist_ok=True)

