"""Build concrete instances that land in a given case of the analysis, for cross-checking every
case formula against the simulator (the formula must be <= the algorithm's true ratio).

Parameters: case in {C1, C4, C5, C6}, m = |M|, ko = #{candidates better than ihat other than i*},
m2 = #{i in M : v_i < v_ihat}. The built instance is checked to have exactly these statistics.
"""
from __future__ import annotations

import numpy as np

from ..core import Instance


def build(case: str, m: int, ko: int, m2: int, theta: float) -> Instance:
    v, vh = [], []
    add = lambda val, pred: (v.append(float(val)), vh.append(float(pred)))
    j = iter(np.linspace(0.0, 0.9, 64))                     # distinct small offsets
    if case == "C1":                                         # ihat = i* in M
        assert ko == 0 and m2 == m - 1
        add(1000.0, 100.0)
        for _ in range(m - 1):
            add(10.0 + next(j), 99.0 - next(j))
    elif case == "C4":                                       # ihat in M, i* not
        add(1.0, 100.0)
        add(50.0, 50.0)
        above_M = m - 1 - m2
        assert 0 <= above_M <= ko
        for q in range(ko):
            val = 2.0 + 40.0 * (q + 1) / (ko + 1) + next(j)
            add(val, 99.0 - next(j) if q < above_M else val)
        for _ in range(m2):
            add(0.5 + 0.4 * next(j), 60.0 + 10 * next(j))
    elif case == "C5":                                       # ihat not in M, i* in M
        add(100.0, 100.0)
        add(1000.0, 1.0)
        above_M = m - 1 - m2
        assert 0 <= above_M <= ko
        for q in range(ko):
            val = 110.0 + 80.0 * (q + 1) / (ko + 1) + next(j)
            add(val, 5.0 + next(j) if q < above_M else 95.0 - 5 * next(j))
        for _ in range(m2):
            add(20.0 + 50 * next(j), 2.0 + next(j))
    elif case == "C6":                                       # neither in M
        add(100.0, 100.0)
        add(200.0, 95.0)
        above_M = m - m2
        assert 0 <= above_M <= ko
        for q in range(ko):
            val = 110.0 + 80.0 * (q + 1) / (ko + 1) + next(j)
            add(val, 5.0 + next(j) if q < above_M else 94.0 - 5 * next(j))
        for _ in range(m2):
            add(20.0 + 50 * next(j), 2.0 + next(j))
    else:
        raise ValueError(case)
    inst = Instance(np.array(v), np.array(vh), name=f"case:{case}:m{m}:k{ko}:m2_{m2}")
    _check(inst, case, m, ko, m2, theta)
    return inst


def stats(inst: Instance, theta: float):
    M = set(np.where(inst.errors > theta)[0])
    ih, ist = inst.i_hat, inst.i_star
    vi = inst.v[ih]
    ko = int(sum(1 for i in range(inst.n) if inst.v[i] > vi and i != ist))
    m2 = int(sum(1 for i in M if inst.v[i] < vi))
    return {"m": len(M), "ko": ko, "m2": m2, "ihat_in_M": ih in M, "istar_in_M": ist in M,
            "ihat_is_istar": ih == ist}


def _check(inst, case, m, ko, m2, theta):
    s = stats(inst, theta)
    want = {"C1": (True, True, True), "C4": (False, True, False),
            "C5": (False, False, True), "C6": (False, False, False)}[case]
    got = (s["ihat_is_istar"], s["ihat_in_M"], s["istar_in_M"])
    assert got == want, (case, s)
    assert (s["m"], s["m2"]) == (m, m2), (case, m, ko, m2, s)
    if case != "C1":
        assert s["ko"] == ko, (case, s)
