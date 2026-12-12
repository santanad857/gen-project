# Wet Wall

People play a browser game where they stack layers of wet clay that dry at a
hidden rate k, choosing each turn to build, wait, or poke. A Gen.jl model infers k from what the
player has seen and plans one step ahead; compare it (and a neural network) to people's choices.

## Layout

- `game/` - the browser game and the Google Apps Script that logs plays to a sheet
- `model/` - Julia model: physics, generative model, SMC inference, planner, data cleaning
- `scripts/` - Julia scripts that run the model on the human data
- `analysis/` - Python: network, model comparison, round-level stats, figures
- `data/` - `raw_export.tsv` is the full sheet export, `test_rounds.tsv` is a small test set
- `results/` - output tables, figures in `results/figures/`

## Running

Have Julia and Python installed and run:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"
pip install -r requirements.txt
```

Then from the repo root, `bash run_all.sh`. Steps run in order and each one reads
the previous step's output.
