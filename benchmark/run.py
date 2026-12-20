"""Breaks training runs on purpose and grades the diagnoses. Writes results.json.

python benchmark/run.py [--stage dev] [--seeds 5]
"""

import argparse
import collections
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import torch  # noqa: E402

import whynan  # noqa: E402
from faults import FAULTS  # noqa: E402

LIMIT = 600


def train(job, every=100):
    """Trains until something breaks. Returns whynan's report, or None if nothing did."""
    step = whynan.watch(job.step, job.model, job.optimizer, every=every)
    for n in range(LIMIT):
        if job.schedule:
            for g in job.optimizer.param_groups:
                g["lr"] = job.schedule(n)
        batch = job.on_batch(n, job.model.batch(job.g))
        try:
            step(batch)
        except whynan.TrainingFailed as e:
            return e.report, step
        job.between(n)
    return None, step


def one(args):
    name, task, seed = args
    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    stage, _, make = FAULTS[name]
    job, truth = make(task, seed)
    began = time.time()
    report, _ = train(job)
    row = dict(fault=name, stage=stage, task=task, seed=seed, truth=truth.cause)
    if report is None:
        return row | dict(broke=False)
    off_by_one = 1 if truth.cause == "interference" else 0  # changed after step n means: differs from step n + 1 on
    return row | dict(
        broke=True,
        step=report.step,
        cause=report.cause,
        right=report.cause == truth.cause,
        culprit=None if truth.culprit is None else report.culprit == truth.culprit + off_by_one,
        examples=None if truth.examples is None else set(report.examples) == set(truth.examples),
        origin=None if truth.op is None else bool(report.origin and truth.op in report.origin.explain()),
        explanation=report.origin.explain() if report.origin else "",
        summary=report.summary,
        replayed=report.replayed,
        seconds=round(time.time() - began, 2),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["dev", "held out"])
    ap.add_argument("--fault")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(HERE / "results.json"))
    a = ap.parse_args()
    todo = [
        (n, t, s)
        for n, (stage, tasks, _) in FAULTS.items()
        for t in tasks
        for s in range(a.seeds)
        if a.stage in (None, stage) and a.fault in (None, n)
    ]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(one, todo))
    Path(a.out).write_text(json.dumps(rows, indent=1))
    share = lambda xs: f"{sum(xs)}/{len(xs)}" if xs else "-"  # noqa: E731
    print(f"{'fault':32s} {'broke':>6s} {'cause':>6s} {'step':>6s} {'examples':>8s} {'operation':>9s}   wrong causes")
    for n in FAULTS:
        mine = [r for r in rows if r["fault"] == n]
        if mine:
            hit = [r for r in mine if r["broke"]]
            col = lambda k, hit=hit: share([r[k] for r in hit if r[k] is not None])  # noqa: E731
            wrong = collections.Counter(r["cause"] for r in hit if not r["right"])
            print(
                f"{n:32s} {share([r['broke'] for r in mine]):>6s} {col('right'):>6s} {col('culprit'):>6s} {col('examples'):>8s} {col('origin'):>9s}   {dict(wrong) or ''}"
            )
