"""Animated replay of one algorithm on one instance with one arrival sequence.

Each frame adds one arrival: a bar at height v_i, a hollow marker at the prediction vhat_i,
the trigger of the switch (if any) in red, the top-predicted candidate ihat outlined, and the
true best starred. Vertical lines show tau, beta (COSP) and t_M. A text panel shows the mode,
P(nobody hired yet), this candidate's hire probability and the running E[value]/v*.
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..core import Algorithm, Instance


def trace(alg: Algorithm, inst: Instance, times: np.ndarray) -> list:
    """Per-arrival record: index, time, value, prediction, hire prob, P(alive before),
    running E[value], mode after this arrival."""
    order = np.argsort(times, kind="stable")
    alg.reset(inst.vhat, inst.dists)
    alive, ev, out = 1.0, 0.0, []
    for i in order:
        p = float(alg.step(int(i), float(times[i]), float(inst.v[i])))
        rec = {"i": int(i), "t": float(times[i]), "v": float(inst.v[i]), "vhat": float(inst.vhat[i]),
               "p": p, "alive_before": alive}
        ev += alive * p * inst.v[i]
        alive *= 1 - p
        sw = alg.switch_info()
        rec.update({"ev": ev, "alive_after": alive, "mode": "secretary" if sw[0] else "prediction",
                    "t_M": sw[1], "trigger": sw[2]})
        out.append(rec)
    return out


def draw_frame(ax, axt, alg: Algorithm, inst: Instance, recs: list, k: int, title: str | None = None):
    """Draw the state after arrival k (0-indexed) on the given axes. Used by animate() and the
    web app."""
    vmax = max(inst.v.max(), inst.vhat.max()) * 1.15
    tau = getattr(alg, "tau", None)
    beta = getattr(alg, "beta", None)
    ax.clear(); axt.clear(); axt.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, vmax)
    ax.set_xlabel("arrival time t"); ax.set_ylabel("value")
    ax.set_title(title or f"{alg.name} on {inst.name}", fontsize=9)
    if tau is not None:
        ax.axvline(tau, color="0.5", ls="--", lw=1); ax.text(tau, vmax * 0.97, " tau", fontsize=8, color="0.4")
    if beta is not None:
        ax.axvline(beta, color="tab:purple", ls=":", lw=1); ax.text(beta, vmax * 0.92, " beta", fontsize=8, color="tab:purple")
    shown = recs[: k + 1]
    cur = shown[-1]
    if cur["t_M"] is not None:
        ax.axvline(cur["t_M"], color="tab:red", lw=1); ax.text(cur["t_M"], vmax * 0.87, " t_M", fontsize=8, color="tab:red")
    for r in shown:
        hp = r["alive_before"] * r["p"]          # unconditional probability this candidate is hired
        color = "tab:red" if r["i"] == cur["trigger"] else ("tab:green" if hp > 0 else "tab:blue")
        ec = "black" if r["i"] == inst.i_hat else "none"
        ax.bar(r["t"], r["v"], width=0.012, color=color, edgecolor=ec, lw=1.5, alpha=0.85)
        ax.plot(r["t"], r["vhat"], marker="o", mfc="none", mec="0.2", ms=6)
        if r["i"] == inst.i_star:
            ax.plot(r["t"], r["v"] * 1.04, marker="*", color="gold", mec="k", ms=11)
        if hp > 0:
            ax.text(r["t"], max(r["v"], r["vhat"]) + vmax * 0.02, f"P(hire)={hp:.2f}", ha="center", fontsize=7)
    handles = [Line2D([], [], ls="none", marker="o", mfc="none", mec="0.2", label="prediction vhat"),
               Patch(color="tab:blue", label="arrival"),
               Patch(color="tab:red", label="switch trigger"),
               Patch(color="tab:green", label="hired with prob > 0"),
               Patch(facecolor="white", edgecolor="black", lw=1.5, label="ihat (outlined)"),
               Line2D([], [], ls="none", marker="*", color="gold", mec="k", ms=10, label="true best")]
    ax.legend(handles=handles, loc="upper left", fontsize=7, framealpha=0.85)
    lines = [f"arrival {k + 1}/{len(recs)}: candidate {cur['i']}",
             f"t = {cur['t']:.3f}", f"v = {cur['v']:.3f}   vhat = {cur['vhat']:.3f}",
             f"error = {abs(1 - cur['vhat'] / cur['v']):.3f}",
             "", f"mode: {cur['mode']}",
             f"hire prob if none hired yet: {cur['p']:.3f}",
             f"P(hire this one): {cur['alive_before'] * cur['p']:.3f}",
             f"P(nobody hired yet): {cur['alive_after']:.3f}",
             f"running E[value]/v*: {cur['ev'] / inst.v_star:.3f}",
             "", f"eps = {inst.eps:.3f}", f"theta = {getattr(alg, 'theta', None)}"]
    axt.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8.5)


def animate(alg: Algorithm, inst: Instance, times: np.ndarray, path: str | None = None,
            interval_ms: int = 700, title: str | None = None):
    recs = trace(alg, inst, times)
    fig, (ax, axt) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [3, 1.25]})

    def draw(k):
        draw_frame(ax, axt, alg, inst, recs, k, title)
        fig.tight_layout()

    anim = FuncAnimation(fig, draw, frames=len(recs), interval=interval_ms, repeat=False)
    if path:
        anim.save(path, writer=PillowWriter(fps=max(1, 1000 // interval_ms)))
        draw(len(recs) - 1)
        fig.savefig(path.rsplit(".", 1)[0] + "_final.png", dpi=120)
        plt.close(fig)
    return anim
