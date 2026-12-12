# this file records the model's belief about k turn by turn for two real human rounds, one
# slow-drying (k = 0.04) and one fast-drying (k = 0.25), for the "belief narrowing" figure.
# each row is the belief after one turn, summarized as a mean and a 90% interval, so plotting
# them shows the interval shrinking toward the true k as observations come in
#
# writes results/belief_example.csv
# run from the repo root:  julia --project=. scripts/belief_example.jl data/raw_export.tsv

include("../model/clean.jl")
include("../model/planner.jl")
using Random, Printf
Random.seed!(966) # fixed seed so SMC gives the same beliefs every run

rounds, _ = clean_rounds(length(ARGS) >= 1 ? ARGS[1] : "data/raw_export.tsv")
mkpath("results") # create the output folder if it doesn't exist yet
open("results/belief_example.csv", "w") do io
    println(io, "label,player,true_k,turn,action,mean,lo,hi")
    for target in (0.04, 0.25)
        # pick the longest round at this k, since more turns means more of the narrowing to show
        candidates = filter(r -> Float64(r[:k]) == target, rounds)
        r = candidates[argmax([length(r[:log]) for r in candidates])]
        steps = replay(r)
        cfg = Config(r[:cfg])

        # turn 0 row, for it summarize 2000 draws from the prior with equal weights instead
        prior = summarize(prior_belief(2000).ks, fill(1 / 2000, 2000))
        @printf(io, "k=%.2f,%s,%.2f,0,start,%.4f,%.4f,%.4f\n", target, r[:playerId], target, prior.mean, prior.lo, prior.hi)

        # one row per turn: the belief after seeing that turn's observations.
        # smc_beliefs returns one belief per step, so zip lines each belief up with its step
        for (s, b) in zip(steps, smc_beliefs(steps, cfg))
            sm = summarize(b.ks, b.w) # weighted mean + 90% interval of k
            @printf(io, "k=%.2f,%s,%.2f,%d,%s,%.4f,%.4f,%.4f\n", target, r[:playerId], target, s.t, s.action, sm.mean, sm.lo, sm.hi)
        end
    end
end
println("wrote results/belief_example.csv")
