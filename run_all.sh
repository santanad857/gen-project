#!/usr/bin/env bash
# this file reproduces every result from the raw sheet export (File → Download → .tsv),
# saved as data/raw_export.tsv. every output goes in results/ (figures in results/figures/)
#   1. julia: run the models on the human data and make the simulated training data
#   2. python: train the network, compare models, and draw the figures
# the order matters since each step reads files written by the steps before it
#
# needs Julia (run `julia --project=. -e 'using Pkg; Pkg.instantiate()'` once first)
# and Python 3 with numpy, pandas, scipy, scikit-learn, matplotlib
# run from the repo root:  bash run_all.sh

# stop at the first failing step (-e), on unset variables (-u), and if any command in a pipe fails
# (pipefail), so later steps never run on missing or stale files
set -euo pipefail

# --- julia: models ---
julia --project=. scripts/run_planner.jl  data/raw_export.tsv   # inference + planner on every human decision → decisions.csv
julia --project=. scripts/nn_data.jl      data/raw_export.tsv   # simulated training games + human features → nn_train.csv, nn_human.csv
julia --project=. scripts/belief_example.jl data/raw_export.tsv # beliefs for figure 1 → belief_example.csv

# --- python: analysis ---
python3 analysis/train_nn.py                                  # neural network → nn_scores.csv
python3 analysis/analysis.py                                  # model comparison table (needs the 3 steps above) → model_comparison.csv
python3 analysis/rounds.py data/raw_export.tsv                # build spacing, first build, scores, slumps → rounds.csv, rounds_by_k.csv
python3 analysis/figures.py                                   # figures 1–3 (needs everything above) → results/figures/
