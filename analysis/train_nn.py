"""this file trains the neural network comparison model

a feedforward network learns to map what a player sees (features from nn_data.jl) directly to
the best action, from simulated games labelled with the best action under the true k. It never
infers k explicitly, whatever it knows about drying speed has to be absorbed into its weights.

writes results/nn_scores.csv: the network's logit (log-odds of "build") for every human
decision, which analysis.py turns into choice probabilities the same way as the planner's dq
run from the repo root:  python3 analysis/train_nn.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("results/nn_train.csv")
human = pd.read_csv("results/nn_human.csv")
features = [c for c in train.columns if c != "label"] # the FEATURE_NAMES columns

# hold out 20% of the simulated decisions to check accuracy. stratify keeps the same
# build/don't-build ratio in both parts
X, y = train[features].values, train["label"].values
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=966, stratify=y)

# two hidden layers of 32 units. inputs are standardized first since features have very different
# scales (turn fraction vs. poke reading). early stopping ends training once a validation split
# stops improving
net = make_pipeline(
    StandardScaler(),
    MLPClassifier(hidden_layer_sizes=(32, 32), alpha=1e-4, early_stopping=True,
                  max_iter=300, random_state=966),
)
net.fit(X_tr, y_tr)

# compare to always guessing the more common label, which is what a useless network would do
acc = net.score(X_te, y_te)
majority = max(y_te.mean(), 1 - y_te.mean())
print(f"training examples: {len(X_tr)}, held-out accuracy: {acc:.3f} (always-'wait' baseline: {majority:.3f})")

# P(build) for every human decision, converted to log-odds so it's on the same kind of scale as dq.
# clip first so log(0) can't happen
p = net.predict_proba(human[features].values)[:, 1]
p = np.clip(p, 1e-6, 1 - 1e-6)
out = human[["player", "round", "t", "built"]].copy()
out["nn_logit"] = np.log(p / (1 - p))
out.to_csv("results/nn_scores.csv", index=False)
print(f"wrote results/nn_scores.csv ({len(out)} human decisions)")
