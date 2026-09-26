"""Shortlist size x truncation sweep for the second stage, on the 3-seed first stage."""
import time, numpy as np
from config import WORK, SEED
from stage2_experiment import stage2, BASE
t = time.time()
s1 = np.load(WORK / "stage1_oof_seeds.npy")[1]
for K in (6, 8, 10, 12):
    for trunc in (5, 10):
        r, _ = stage2(s1, K=K, trunc=trunc)
        print(f"K={K:2d} trunc={trunc:2d}          {r}  {time.time()-t:.0f}s", flush=True)
for K in (8, 10, 12):
    r, _ = stage2(s1, K=K, trunc=10, seeds=(SEED, 7, 2024))
    print(f"K={K:2d} trunc=10 3seed-s2   {r}  {time.time()-t:.0f}s", flush=True)
