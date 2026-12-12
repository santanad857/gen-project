"""this file looks at round-level behaviour: did people pace their building to the drying rate?

for each round: score, whether it slumped or ended with a weak joint, the turn of the first build,
pokes before it, and the average spacing (turns) between consecutive builds. compared with the
k-aware strategy (the planner's base policy, which knows k) playing the same round.

writes results/rounds.csv and results/rounds_by_k.csv
run from the repo root:  python3 analysis/rounds.py data/raw_export.tsv
"""
import csv
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# same players dropped as TEST_PLAYERS + REPEAT_SESSIONS in model/clean.jl
EXCLUDE = {"9945b591", "03c7b4d3", "2489c66c", "1965cb5d"}

path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_export.tsv"
rows = list(csv.reader(open(path), delimiter="\t"))
ix = {k: i for i, k in enumerate(rows[0])} # column name -> column index
# keep non-practice rounds from included players, parsing each round's json log
rounds = [json.loads(r[ix["json"]]) for r in rows[1:]
          if r[ix["playerId"]] not in EXCLUDE and r[ix["practice"]] == "FALSE"]
cfg = rounds[0]["cfg"] # every round uses the same constants, so take the first


# --- the same physics and base policy as model/physics.jl and model/planner.jl ---
def firmness(placed, t, k):
    """
    Stiffness of a layer (wet = soft, dry = stiff), same as stiffness(moisture(...)) in physics.jl.
    - 'placed': turn the layer was placed
    - 't': current turn
    - 'k': drying rate
    Returns stiffness in [S_MIN, S_MAX]
    """
    return cfg["S_MIN"] + (cfg["S_MAX"] - cfg["S_MIN"]) * (1 - np.exp(-k * (t - placed)))


def compressions(placed, t, k, extra=0.0):
    """
    How much each layer is squashed by the weight on top of it, same as physics.jl.
    - 'placed': turn each layer was placed, bottom to top
    - 't': current turn
    - 'k': drying rate
    - 'extra': additional weight on top (the final load test)
    Returns compression of each layer, bottom to top
    """
    n = len(placed)
    # layer i carries every layer above it (n - 1 - i of them) plus the extra weight
    return [(cfg["LAYER_W"] * (n - 1 - i) + extra) / firmness(placed[i], t, k) for i in range(n)]


def base_policy_builds(placed, t, k):
    """
    Whether the k-aware strategy builds at turn t, same as base_policy in planner.jl.
    - 'placed': turn each layer was placed, bottom to top
    - 't': current turn
    - 'k': drying rate
    Returns True to build, False to wait
    """
    # top layer too dry to bond, so building would make a weak joint
    if np.exp(-k * (t - placed[-1])) < cfg["M_BOND"]:
        return False
    after = placed + [t] # the wall if we build now
    # must survive next turn with no extra weight, and the final load test at the end of the round
    survives_next_turn = all(x <= cfg["C_MAX"] for x in compressions(after, t + 1, k))
    survives_final_test = all(x <= cfg["C_MAX"] for x in compressions(after, cfg["N_TURNS"], k, cfg["FINAL_LOAD"]))
    return survives_next_turn and survives_final_test


def strategy_build_turns(k):
    """
    Turns at which the k-aware strategy builds, playing a whole round from the one-layer wall.
    - 'k': drying rate
    Returns a list of build turns, in order (empty if it never builds)
    """
    placed, turns = [0], [] # every round starts with one fresh layer, placed at turn 0
    for t in range(cfg["N_TURNS"]):
        if base_policy_builds(placed, t, k):
            placed.append(t) # new layer is placed at the turn it was built
            turns.append(t)
    return turns


def has_weak_joint(placed, k):
    """
    Whether any joint is weak, same as weakBond in sim.js: joint i is weak if layer i had dried
    below M_BOND by the time layer i+1 went on it.
    - 'placed': turn each layer was placed, bottom to top
    - 'k': drying rate
    Returns True if at least one joint is weak
    """
    return any(np.exp(-k * (placed[i + 1] - placed[i])) < cfg["M_BOND"] for i in range(len(placed) - 1))


# one record per round
records = []
for r in rounds:
    log = r["log"]
    # log entries store the turn after the action, so the action was chosen at t - 1
    build_turns = [e["t"] - 1 for e in log if e["action"]["type"] == "build"]
    first = build_turns[0] if build_turns else None
    # pokes before the first build (every poke if they never built)
    pokes_before = sum(1 for e in log if e["action"]["type"] == "poke" and (first is None or e["t"] - 1 < first))
    placed = [0] + build_turns # starting layer + every built layer
    records.append(dict(player=r["playerId"], k=r["k"], score=r["score"], slumped=r["slumpedAt"] >= 0,
                        weak_joint=has_weak_joint(placed, r["k"]), n_builds=len(build_turns),
                        first_build=first, pokes_before_first=pokes_before,
                        # average turns between consecutive builds, needs at least 2 builds
                        build_gap=np.mean(np.diff(build_turns)) if len(build_turns) >= 2 else np.nan))
df = pd.DataFrame(records)

# averages per drying rate. mean skips NaN, so build_gap only averages rounds with 2+ builds
by_k = df.groupby("k").agg(rounds=("score", "size"), mean_score=("score", "mean"),
                           slump_rate=("slumped", "mean"), weak_joint_rate=("weak_joint", "mean"),
                           builds=("n_builds", "mean"), build_gap=("build_gap", "mean"),
                           first_build=("first_build", "mean"), pokes_before_first=("pokes_before_first", "mean"))
# the same numbers for the k-aware strategy, playing a round at each k
strategy = {k: strategy_build_turns(k) for k in by_k.index}
by_k["strategy_builds"] = [len(strategy[k]) for k in by_k.index]
by_k["strategy_gap"] = [np.mean(np.diff(strategy[k])) for k in by_k.index] # NaN if it builds < 2 times
by_k["strategy_first_build"] = [strategy[k][0] for k in by_k.index] # assumes it builds at least once
print(by_k.round(2).to_string())
print(f"\noverall: mean score {df.score.mean():.2f}, slump rate {df.slumped.mean():.2f}, "
      f"zero-score rounds {(df.score == 0).mean():.2f}")

# if people adapt to k, slower drying (smaller k) should mean builds further apart and a later
# first build, i.e. negative rank correlations. rounds without enough builds are left out
g = df.dropna(subset=["build_gap"])
rho, p = spearmanr(g.k, g.build_gap)
print(f"do people space builds further apart when clay dries slower? Spearman(k, spacing) = {rho:.2f} (p = {p:.3f}, {len(g)} rounds)")
f = df.dropna(subset=["first_build"])
rho, p = spearmanr(f.k, f.first_build)
print(f"first build vs k: Spearman = {rho:.2f} (p = {p:.2f})")
df.to_csv("results/rounds.csv", index=False)
by_k.to_csv("results/rounds_by_k.csv")
