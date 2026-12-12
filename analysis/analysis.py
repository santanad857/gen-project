"""this file compares every model on the human build/don't-build choices.

each model gives one number per decision (a "signal"):
  1. full model: Q(build) - Q(wait) from inference + planner (results/decisions.csv)
  2. knows-k planner: the same, but given the true k so there's no inference
  3. neural network: its log-odds of "build" (results/nn_scores.csv)
every model gets the same 2-parameter link to choices, fit by max likelihood:
      P(build) = 1 / (1 + exp(-(beta * signal + bias)))
baselines: chance (0 parameters) and bias-only (1 parameter)

writes results/model_comparison.csv and results/decisions_all_models.csv, and prints the
summary numbers used in the paper
run from the repo root:  python3 analysis/analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

dec = pd.read_csv("results/decisions.csv")
nn = pd.read_csv("results/nn_scores.csv")
# the files are joined by row position, so make sure every row is the same decision
assert (dec[["player", "round", "t"]].values == nn[["player", "round", "t"]].values).all()
d = dec.copy()
d["nn_logit"] = nn["nn_logit"].values
y = d["built"].values # 1 = built, 0 = waited or poked


def fit_link(signal, y):
    """
    Fit beta and bias for P(build) = sigmoid(beta * signal + bias) by max likelihood.
    - 'signal': one number per decision from a model
    - 'y': 1 if the player built, 0 otherwise
    Returns (loglik, beta, bias)
    """
    # C = inf turns off regularization, so this is plain max likelihood
    m = LogisticRegression(C=np.inf, max_iter=1000).fit(signal.reshape(-1, 1), y)
    # clip so log(0) can't happen when the fit is very confident
    p = np.clip(m.predict_proba(signal.reshape(-1, 1))[:, 1], 1e-12, 1 - 1e-12)
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    return ll, m.coef_[0, 0], m.intercept_[0]


def loglik_bias_only(y):
    """
    Log likelihood of the bias-only baseline, which ignores the situation and predicts the
    overall build rate for every decision (the max likelihood value for one constant).
    - 'y': 1 if the player built, 0 otherwise
    Returns the log likelihood
    """
    p = y.mean()
    return np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))


# model name -> column holding its signal
models = {
    "full model (inference + planner)": "dq_full",
    "knows-k planner": "dq_truek",
    "neural network": "nn_logit",
}
# each row: (model, loglik, number of parameters, beta, bias). chance predicts 0.5 every time
rows = [("chance", len(y) * np.log(0.5), 0, np.nan, np.nan),
        ("bias only", loglik_bias_only(y), 1, np.nan, np.nan)]
for name, col in models.items():
    ll, b, c = fit_link(d[col].values, y)
    rows.append((name, ll, 2, b, c))
table = pd.DataFrame(rows, columns=["model", "loglik", "n_params", "beta", "bias"])
table["delta_vs_bias_only"] = table["loglik"] - table.loc[1, "loglik"] # row 1 is bias only
table["AIC"] = 2 * table["n_params"] - 2 * table["loglik"] # lower is better, penalizes parameters
table.to_csv("results/model_comparison.csv", index=False)

print(f"decisions: {len(d)}, players: {d.player.nunique()}, rounds: {d.groupby(['player','round']).ngroups}")
print(f"actions: {d.action.value_counts().to_dict()}  build rate: {y.mean():.3f}\n")
print(table.round(2).to_string(index=False))

# ---------------------------------------------------------------- bootstrap over players
# is the full model's advantage over the network reliable, or driven by a few players?
# resample whole players (not single decisions) since one player's choices aren't independent,
# refit both models on each resample, and look at the spread of the log-lik difference
rng = np.random.default_rng(966)
players = d.player.unique()
diffs = []
for _ in range(500):
    pick = rng.choice(players, size=len(players), replace=True)
    b = pd.concat([d[d.player == p] for p in pick])
    yb = b["built"].values
    diffs.append(fit_link(b["dq_full"].values, yb)[0] - fit_link(b["nn_logit"].values, yb)[0])
diffs = np.array(diffs)
print(f"\nfull model minus network, log-lik (bootstrap over players): mean {diffs.mean():.1f}, "
      f"95% CI [{np.percentile(diffs, 2.5):.1f}, {np.percentile(diffs, 97.5):.1f}], "
      f"P(full > network) = {(diffs > 0).mean():.2f}")

# ---------------------------------------------------------------- descriptive results
# build rate per k for humans vs. how often each model prefers building (dq > 0)
opt = (d["dq_truek"] > 0).astype(float)
by_k = d.groupby("k").agg(decisions=("built", "size"), human_build_rate=("built", "mean"))
by_k["knows_k_says_build"] = opt.groupby(d["k"]).mean()
by_k["full_model_says_build"] = (d["dq_full"] > 0).groupby(d["k"]).mean()
print("\nbuild rates by drying rate k:\n", by_k.round(3).to_string())

# only decisions where the full model clearly prefers one action (|dq| > 0.25 layers),
# and how often humans did what it preferred
clear = d[np.abs(d["dq_full"]) > 0.25]
agree = ((clear["dq_full"] > 0) == (clear["built"] == 1)).mean()
print(f"\ndecisions where the full model clearly prefers one action: {len(clear)}; human agrees {agree:.3f}")
early = clear[clear["dq_full"] < 0] # model says don't build
print(f"   when the model says DON'T build: humans built anyway {early['built'].mean():.3f} of the time")
late = clear[clear["dq_full"] > 0] # model says build
print(f"   when the model says BUILD:       humans built {late['built'].mean():.3f} of the time")

# how often people poke, and whether pokes happen early in the round
pokes = d["action"] == "poke"
print(f"\npokes: {pokes.mean():.3f} of decisions; poke rate by turn (t=0..4): "
      f"{[round(pokes[d.t == t].mean(), 2) for t in range(5)]}, later turns: {pokes[d.t >= 5].mean():.2f}")

# every decision with every model's signal, for figures.py
d.to_csv("results/decisions_all_models.csv", index=False)
