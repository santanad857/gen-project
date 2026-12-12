
# run inference + planner on every real decision and save the results
# Writes results/decisions.csv: one row per human decision, with the model's value
# difference under the full model (inference + planner) and the knows-k planner.
#
# Run from the repo root:  julia --project=. scripts/run_planner.jl data/raw_export.tsv
 
include("../model/clean.jl")
include("../model/planner.jl")
using Random, Printf
Random.seed!(966)
 
path = length(ARGS) >= 1 ? ARGS[1] : "data/raw_export.tsv"
rounds, report = clean_rounds(path)
println("export rows: $(report.rows), kept rounds: $(report.kept), dropped: $(report.dropped)")
println("players: $(report.players) ($(report.complete_players) finished all 6 rounds)")
 
mkpath("results")
open("results/decisions.csv", "w") do io
    println(io, "player,round,k,t,n_layers,action,built,dq_full,dq_truek")
    for r in rounds
        full = decisions(r)
        tk = decisions(r; true_k = true)
        for (i, s) in enumerate(replay(r))
            @printf(io, "%s,%d,%.2f,%d,%d,%s,%d,%.4f,%.4f\n", r[:playerId], r[:roundIndex], r[:k],
                    s.t_before, length(s.placed_before), s.action, s.action == :build,
                    full[i].dq, tk[i].dq)
        end
    end
end
println("wrote results/decisions.csv")