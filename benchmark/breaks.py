"""Checks that the planted faults really break training, without whynan being involved."""

import collections
import math
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch

from faults import FAULTS

warnings.simplefilter("ignore")
torch.set_num_threads(2)
for name, (stage, tasks, make) in FAULTS.items():
    if len(sys.argv) > 1 and stage != sys.argv[1]:
        continue
    seen = collections.Counter()
    for task in tasks:
        for seed in range(5):
            job, _ = make(task, seed)
            how = "never"
            for n in range(600):
                if job.schedule:
                    for g in job.optimizer.param_groups:
                        g["lr"] = job.schedule(n)
                try:
                    loss = float(job.step(job.on_batch(n, job.model.batch(job.g))).detach())
                except Exception as e:
                    how = type(e).__name__
                    break
                if not math.isfinite(loss):
                    how = "nan"
                    break
                job.between(n)
            seen[task, how] += 1
    print(f"{name:34s}", dict(seen))
