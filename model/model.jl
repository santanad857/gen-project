# this file includes the generative model written in Gen

using Gen
include("physics.jl")
include("data.jl")

# log uniform prior on drying rate (log(k))
# since drying rate raised to e^, log-uniform ensures that
# each jump is treated equal. prior covers true (0.04-0.25) range with room on both sides
const LOG_K_MIN = log(0.01)
const LOG_K_MAX = log(0.5)

# generative model for first 'T' turns of one round
#   -steps is the replayed round from data.jl (conditioning on what player did so model sees
#    what player saw)
#   random choices with address:
#    - :log_k hidden drying rate
#    - (:y, i, j) observed height of layer j after turn i
#    - (:poke, i) observed firmness reading after turn i (for pokes only)
@gen function round_model(T::Int, steps::Vector{Step}, cfg::Config)
    log_k ~ uniform(LOG_K_MIN, LOG_K_MAX)
    k = exp(log_k)
    for i in 1:T
        s = steps[i]
        # what the physics says the wall looks like after turn i, if the rate is k
        predicted = positions(s.placed, s.t, k, cfg)
        for j in eachindex(predicted)
            {(:y, i, j)} ~ normal(predicted[j], cfg.OBS_SD)
        end
        if s.poke !== nothing
            firmness = stiffness(moisture(s.placed[s.poke_layer], s.t, k), cfg)
            {(:poke, i)} ~ normal(firmness, cfg.POKE_SD)
        end
    end
    return k
end

# the observed values from turn 'i' packaged as Gen choice map (dictionary from addresses
# in the model to values that were actually seen)
function observations(steps::Vector{Step}, i::Int)
    obs = choicemap()
    s = steps[i]
    for (j, y) in enumerate(s.y)
        obs[(:y, i, j)] = y
    end
    if s.poke !== nothing
        obs[(:poke, i)] = s.poke
    end
    return obs
end

# merge turns 1 through T
function observations_upto(steps::Vector{Step}, T::Int)
    obs = choicemap()
    for i in 1:T
        obs = merge(obs, observations(steps, i))
    end
    return obs
end
