# this file contains the inference, in two ways:
# 1. grid_posterior: nearly exact, possible since k is just one number, and is used as an answer
#    key to check SMC
# 2. smc_beliefs: SMC. This represents the cognitive model of the player: a set of guesses
#    about k, reweighted as each turn's observations arive, with MH moves to keep guesses diverse

include("model.jl")

function grid_posterior(steps::Vector{Step}, cfg::Config, T::Int; n::Int = 400)
    log_ks = range(LOG_K_MIN, LOG_K_MAX; length = n)
    obs = observations_upto(steps, T)
    # for each candidate lk, add it to the observations
    logp = map(log_ks) do lk
        choices = merge(obs, choicemap(:log_k => lk))
        weight, _ = assess(round_model, (T, steps, cfg), choices) # log P(k, observations) = log P(k) + log P(observations | k)
        weight
    end
    probs = exp.(logp .- maximum(logp)) # subtract the max before exp to avoid vals rounding to zero since the numbers are large negative numbers
    probs ./= sum(probs) # normalize
    return exp.(collect(log_ks)), probs # return candidate k values converted from log k + their posterior probs
end

# Random-walk proposal on log k that MH uses by proposing a nearby value that MH accepts or
# rejects so that the particles stay distributed according to the posterior
@gen function log_k_drift(trace, step_size::Float64)
    log_k ~ normal(trace[:log_k], step_size)
end

"""
Run SMC. Before turn 1, sample from prior. After each turn:
  1. step: extend every particle to include new turn's observations and reweight it by how well
           its k predicts them
  2. resample: if a few partcles carry almost all weight, copy those and rop the rest
  3. rejuvenate: use MH to perturb each particle's log k. k never changes so without this resampling
                 would collapse into identical values.
Returns vector with one entry per turn: (ks = particle vals, w = normalized weights)
"""
function smc_beliefs(steps::Vector{Step}, cfg::Config; n_particles::Int = 100, n_mh::Int = 2, step_size::Float64 = 0.15)
    # prior sample step
    state = initialize_particle_filter(round_model, (0, steps, cfg), choicemap(), n_particles)
    beliefs = NamedTuple{(:ks, :w), Tuple{Vector{Float64}, Vector{Float64}}}[] # empty list of (ks, w) pairs, filled one per turn
    argdiffs = (UnknownChange(), NoChange(), NoChange()) # tells Gen which args change between steps: only T changes
    for i in 1:length(steps)
        # grow the model from i-1 turns to i turns, fill in turn i's observations, and multiply
        # each particle's weight by P(turn i observations | its k)
        particle_filter_step!(state, (i, steps, cfg), argdiffs, observations(steps, i))
        # ESS = effective number of particles; if under half, copy heavy particles, drop light ones, reset weights to equal
        maybe_resample!(state; ess_threshold = n_particles / 2)
        # rejuvenate: n_mh MH moves per particle, each proposing a nudged log k and accepting it
        # based on how well it explains all observations so far (turns 1..i)
        for p in 1:n_particles, _ in 1:n_mh
            state.traces[p], _ = mh(state.traces[p], log_k_drift, (step_size,))
        end
        lw = get_log_weights(state)
        w = exp.(lw .- maximum(lw)); w ./= sum(w) # same trick as grid_posterior, subtract max before exp, then normalize
        push!(beliefs, (ks = [exp(tr[:log_k]) for tr in state.traces], w = w)) # save this turn's beliefs: each particle's k (from log k) + its weight
    end
    return beliefs
end

# Weighted mean and a central interval (default 90%) of k from a belief
function summarize(ks::Vector{Float64}, w::Vector{Float64}; level = 0.9)
    order = sortperm(ks)
    cdf = cumsum(w[order])
    lo = ks[order][findfirst(>=((1 - level) / 2), cdf)]
    hi = ks[order][findfirst(>=(1 - (1 - level) / 2), cdf)]
    return (mean = sum(ks .* w), lo = lo, hi = hi)
end
