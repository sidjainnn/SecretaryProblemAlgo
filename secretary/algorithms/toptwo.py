"""TopTwo: Balkanski, Chatzitheodorou, Gkatzelis and Yang, "A Unifying LP Framework for
Secretaries with Predictions", arXiv 2612.13514 (v1, 8 Dec 2026), Algorithm 1 (Section 4.2).

Theorem 1 / Lemma 9: for n >= 3, TopTwo is 1-consistent and 0.306-robust, robustness meaning
P(hire the best) >= 0.306 for EVERY prediction (Definition 5 with the ordinal objective, carried
to cardinal instances by Lemma 7). For n = 1 accept the only candidate; for n = 2 accept the
first arrival if its value is at least the predicted maximum, otherwise the second (proof of
Theorem 1). This plug-in implements all three cases.

Information used (Section 4.2): the identities of the top two predicted candidates i1, i2, the
relative rank of each arrival ("best-so-far" = record), and the comparison q(i, 1) of each
arrival's value with vhat(i1). Cardinal comparisons follow Lemma 7: q(i, 1) is
  '>' if v_i > vhat(i1), or v_i = vhat(i1) and i takes priority over i1 in the tie order,
  '=' if i = i1 and v_i = vhat(i1),
  '<' otherwise.
Tie order: the smaller index has priority (any fixed order is allowed; values are distinct in
secretary.core.Instance, so only exact equalities v_i = vhat(i1) can tie).

Pseudocode, line by line (nesting resolved in results/new_papers/AUDIT.md, item TT-1):
   1  tau_H as in Table 1 (tau_H(j) = 1/4 for j >= 15), tau_O = 1/2, tau_gamma = 1/4, j = 0
   2  mode = Consistency
   5  if q(i,1) is '>': mode = High-Branch; j = j + 1
   8  if mode = High-Branch and i is best-so-far:
   9      if t >= tau_H(j): accept
  11  elif mode = Consistency:
  12      if i = i1:
  13          if i is best-so-far and q(i,1) is '=': accept
  15          else: mode = Ordinal-Branch
  17      elif i = i2:
  18          if i is not best-so-far: mode = Ordinal-Branch
  20      elif i is best-so-far and i2 arrived before t: mode = Ordinal-Branch
  22  if mode = Ordinal-Branch and i is best-so-far:        (top level, not inside line 11)
  23      if t >= tau_O: accept
  25      elif i = i2 and t >= tau_gamma: accept
"""
from __future__ import annotations

import copy

from typing import Optional, Sequence

import numpy as np

from ..core import Algorithm

#: Table 1, tau_H(j) for j = 1..14 (printed to 8 decimals); tau_H(j) = 1/4 for j >= 15.
TAU_H = (0.21759801, 0.22283098, 0.16962946, 0.23107101, 0.19195329, 0.16999554, 0.18886903,
         0.21290227, 0.20089357, 0.15284718, 0.15611480, 0.17143672, 0.19171331, 0.21432903)
TAU_H_TAIL = 0.25


class TopTwo(Algorithm):
    can_switch = True
    consistent = True

    def __deepcopy__(self, memo):
        """All run state is immutable (numbers, strings, None); vhat is never mutated. A shallow
        copy is therefore a full copy (used by adversary.exact_dp to branch on a history)."""
        return copy.copy(self)

    def __init__(self, tau_h: Sequence[float] = TAU_H, tau_h_tail: float = TAU_H_TAIL,
                 tau_o: float = 0.5, tau_gamma: float = 0.25, name: Optional[str] = None):
        self.tau_h, self.tau_h_tail = tuple(tau_h), tau_h_tail
        self.tau_o, self.tau_gamma = tau_o, tau_gamma
        self.name = name or "toptwo"
        self.pbest_robustness = 0.306           # Theorem 1 / Lemma 9

    def params(self):
        return {"tau_O": self.tau_o, "tau_gamma": self.tau_gamma, "tau_H": "Table 1, then 1/4"}

    def claimed_bound(self, inst):
        """Theorem 1 states robustness 0.306 in P(hire the best), which lower-bounds the value
        ratio. No error-dependent (smooth) guarantee is claimed."""
        return 0.306

    def tau_H(self, j: int) -> float:
        return self.tau_h[j - 1] if j <= len(self.tau_h) else self.tau_h_tail

    def fixed_times(self, vhat):
        self._n = len(vhat)            # lets breakpoints() list only the reachable thresholds
        return {}

    def breakpoints(self):
        n = getattr(self, "_n", None)
        jmax = len(self.tau_h) + 1 if n is None else n
        return sorted({self.tau_o, self.tau_gamma} | {self.tau_H(j) for j in range(1, jmax + 1)})

    def reset(self, vhat, dists=None):
        self.vhat = np.asarray(vhat, float)
        self.n = len(self.vhat)
        order = np.argsort(-self.vhat, kind="stable")
        self.i1 = int(order[0])
        self.i2 = int(order[1]) if self.n > 1 else -1
        self.top = float(self.vhat[self.i1])
        self.mode, self.j, self.seen, self.i2_seen = "consistency", 0, -np.inf, False
        self.first = True
        self.t_switch, self.trigger = None, None

    def state_key(self):
        return (self.mode, self.j, self.seen, self.i2_seen, self.first)

    def comparison(self, i: int, v: float) -> str:
        """q(i, 1) for a cardinal instance (Lemma 7)."""
        if v > self.top:
            return ">"
        if v == self.top:
            if i == self.i1:
                return "="
            return ">" if i < self.i1 else "<"
        return "<"

    def _switch(self, mode, i, t):
        self.mode = mode
        if self.t_switch is None:
            self.t_switch, self.trigger = t, i

    def step(self, i, t, v):
        if self.n == 1:
            return 1.0
        if self.n == 2:                 # proof of Theorem 1
            first = self.first
            self.first = False
            return 1.0 if (not first or v >= self.top) else 0.0
        bsf = v > self.seen
        self.seen = max(self.seen, v)
        q = self.comparison(i, v)
        accept = False
        if q == ">":                                            # lines 5-7
            if self.mode != "high":
                self._switch("high", i, t)
            self.j += 1
        if self.mode == "high" and bsf:                         # lines 8-10
            accept = t >= self.tau_H(self.j)
        elif self.mode == "consistency":                        # lines 11-21
            if i == self.i1:
                if bsf and q == "=":
                    accept = True
                else:
                    self._switch("ordinal", i, t)
            elif i == self.i2:
                if not bsf:
                    self._switch("ordinal", i, t)
            elif bsf and self.i2_seen:
                self._switch("ordinal", i, t)
        if not accept and self.mode == "ordinal" and bsf:      # lines 22-26
            accept = t >= self.tau_o or (i == self.i2 and t >= self.tau_gamma)
        if i == self.i2:
            self.i2_seen = True
        return 1.0 if accept else 0.0

    def switch_info(self):
        return (self.t_switch is not None, self.t_switch, self.trigger)
