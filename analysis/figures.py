"""this file makes the three figures for the paper:
  1. fig1_belief.png: the model's belief about k narrowing over a slow and a fast round
  2. fig2_build_spacing.png: turns between builds, people vs. the k-aware strategy
  3. fig3_choices.png: human build rate vs. the full model's value difference

run from the repo root, after the other analysis scripts:  python3 analysis/figures.py
"""
import os

import matplotlib
matplotlib.use("Agg") # draw straight to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# shared colors and a plain style for every figure
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6" # main text, secondary text, gridlines
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
os.makedirs("results/figures", exist_ok=True)

# ---------------------------------------------------------------- fig 1: belief narrowing
# one panel per example round (from belief_example.jl): mean belief as a line, 90% interval
# as a shaded band, the true k as a dashed line, and orange dots on turns the player built
b = pd.read_csv("results/belief_example.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
for ax, (label, g) in zip(axes, b.groupby("label", sort=False)): # sort=False keeps slow first
    true_k = g["true_k"].iloc[0]
    ax.fill_between(g["turn"], g["lo"], g["hi"], color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(g["turn"], g["mean"], color=BLUE, linewidth=2)
    ax.axhline(true_k, color=INK2, linestyle="--", linewidth=1)
    ax.text(15, true_k, " true k", va="center", ha="left", color=INK2, fontsize=9) # just right of the last turn
    builds = g[g["action"] == "build"]
    ax.scatter(builds["turn"], builds["mean"], s=28, color=ORANGE, zorder=3, # zorder draws dots on top
               edgecolor="white", linewidth=1.5, label="player built")
    # log scale since the prior is log-uniform, so the starting band is evenly spread on it
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.04, 0.1, 0.2, 0.4], ["0.02", "0.04", "0.1", "0.2", "0.4"])
    ax.minorticks_off()
    ax.set_title(f"{'Slow' if true_k < 0.1 else 'Fast'}-drying round (k = {true_k:.2f})", color=INK, fontsize=10)
    ax.set_xlabel("turn")
    ax.set_xlim(0, 15)
axes[0].set_ylabel("model's belief about k\n(mean and 90% interval)")
axes[0].legend(frameon=False, loc="upper right", fontsize=8)
fig.savefig("results/figures/fig1_belief.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: build spacing
# one column per k: each round's average turns between builds as a dot (jittered sideways so they
# don't overlap) with a bar at the mean, and the k-aware strategy's spacing as an orange line
r = pd.read_csv("results/rounds.csv")
by_k = pd.read_csv("results/rounds_by_k.csv")
ks = sorted(r["k"].unique())
fig, ax = plt.subplots(figsize=(5.5, 3.4))
rng = np.random.default_rng(966) # fixed seed so the jitter looks the same every run
for i, k in enumerate(ks):
    gap = r.loc[(r["k"] == k) & r["build_gap"].notna(), "build_gap"] # rounds with < 2 builds are left out
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(gap)), gap, s=12, color=BLUE, alpha=0.45, linewidth=0)
    ax.plot([i - 0.25, i + 0.25], [gap.mean()] * 2, color=BLUE, linewidth=2.5)
xs = np.arange(len(ks))
ax.plot(xs, by_k["strategy_gap"], color=ORANGE, linewidth=2, marker="o", markersize=7,
        markeredgecolor="white", markeredgewidth=1.5)
# labels written next to the lines instead of a legend. the strategy label is nudged up so it
# doesn't sit on its own marker
ax.text(xs[0] + 0.15, by_k["strategy_gap"].iloc[0] + 0.15, "k-aware strategy", color=INK, fontsize=9, va="bottom")
ax.text(xs[-1] + 0.3, r.loc[r["k"] == ks[-1], "build_gap"].mean(), "people\n(mean)", color=INK, fontsize=9, va="center")
ax.set_xticks(xs, [f"{k:.2f}" for k in ks])
ax.set_xlabel("drying rate k (slow → fast)")
ax.set_ylabel("turns between builds\n(average within a round)")
ax.set_xlim(-0.5, len(ks) - 0.1) # room on the right for the "people" label
fig.savefig("results/figures/fig2_build_spacing.png")
plt.close(fig)

# ---------------------------------------------------------------- fig 3: choices vs. value
# group decisions by the full model's dq, plot the human build rate in each group with a 95%
# interval, and draw the fitted P(build) curve from analysis.py over them
d = pd.read_csv("results/decisions_all_models.csv")
mc = pd.read_csv("results/model_comparison.csv").set_index("model")
beta, bias = mc.loc["full model (inference + planner)", ["beta", "bias"]]
# bins are narrow near 0 (where most decisions are) and wide at the ends
bins = [-np.inf, -3, -1.5, -0.5, -0.05, 0.05, 0.5, 1.5, 3, np.inf]
d["bin"] = pd.cut(d["dq_full"], bins)
# per bin: median dq (x position), build rate, and number of decisions. observed=True skips empty bins
g = d.groupby("bin", observed=True).agg(x=("dq_full", "median"), rate=("built", "mean"), n=("built", "size"))
se = np.sqrt(g["rate"] * (1 - g["rate"]) / g["n"]) # standard error of a proportion
fig, ax = plt.subplots(figsize=(5.5, 3.4))
xx = np.linspace(d["dq_full"].min(), d["dq_full"].max(), 200)
ax.plot(xx, 1 / (1 + np.exp(-(beta * xx + bias))), color=ORANGE, linewidth=2)
ax.errorbar(g["x"], g["rate"], yerr=1.96 * se, fmt="o", color=BLUE, markersize=6,
            markeredgecolor="white", markeredgewidth=1.5, elinewidth=1.2, capsize=0)
ax.axvline(0, color=INK2, linewidth=0.8) # dq = 0: model is indifferent
# labels written next to the curve and the points instead of a legend
ax.text(xx[0], 1 / (1 + np.exp(-(beta * xx[0] + bias))) - 0.08, f"fitted model (β = {beta:.2f})",
        color=INK, fontsize=9, ha="left")
ax.text(g["x"].iloc[0] + 0.25, g["rate"].iloc[0], "people", color=INK, fontsize=9, ha="left", va="center")
ax.set_xlabel("model's value of building now, Q(build) − Q(wait), in layers")
ax.set_ylabel("share of decisions where\nthe player built")
ax.set_ylim(0, 1)
fig.savefig("results/figures/fig3_choices.png")
plt.close(fig)
print("wrote results/figures/fig1_belief.png, fig2_build_spacing.png, fig3_choices.png")
