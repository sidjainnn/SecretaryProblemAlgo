"""Animated replays of two test cases (GIF + final-frame PNG in results/sim/):
1. Karisani ROSP on a hard instance (true best under-predicted, another candidate over-predicted),
   with an arrival sequence in which the algorithm switches to secretary mode.
2. Karisani COSP on a random-error instance with eps below theta (stays in prediction mode).
"""
import os

import numpy as np

from _common import SIM, write_meta
from secretary import generators as g
from secretary.algorithms import Karisani
from secretary.core import run, sample_times
from secretary.viz.timeline import animate

SEED = 2026

rng = np.random.default_rng(SEED)
inst1 = g.hard_underpredicted_best(8, 0.7, rng)
alg1 = Karisani.rosp()
trng = np.random.default_rng(SEED + 1)
for _ in range(1000):                       # first arrival sequence (from this seed) that switches
    t1 = sample_times(alg1, inst1, trng)
    if run(alg1, inst1, t1).switched:
        break
animate(alg1, inst1, t1, os.path.join(SIM, "demo_timeline_rosp_switch.gif"),
        title="Karisani ROSP, hard instance (n=8, eps=0.7)")

inst2 = g.random_error(8, 0.4, rng)
alg2 = Karisani.cosp()
t2 = sample_times(alg2, inst2, np.random.default_rng(SEED + 2))
animate(alg2, inst2, t2, os.path.join(SIM, "demo_timeline_cosp_noswitch.gif"),
        title="Karisani COSP, random error (n=8, eps=0.4 < theta)")

write_meta("demo_timeline", seed=SEED, cases=[
    {"algorithm": alg1.name, "params": alg1.params(), "instance": inst1.name, "v": inst1.v, "vhat": inst1.vhat, "times": t1},
    {"algorithm": alg2.name, "params": alg2.params(), "instance": inst2.name, "v": inst2.v, "vhat": inst2.vhat, "times": t2}])
print("wrote demo timelines")
