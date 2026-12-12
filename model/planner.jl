# this file hosts the planner/decision half of the model. Given a belief about k (from
# inference) and the wall as it stands, how good is building now vs. not building?

include("inference.jl")

# lowest joint that is a weak bond (too dry), or 'nothing' if none
# joint i sits between layers i and i+1. it's weak if layer i had dried below M_BOND by the time
# layer i+1 went on it. same check as weakBond in sim.js, but recomputed from placement times
first_weak_joint(placed::AbstractVector, k, cfg::Config) = findfirst(i -> moisture(placed[i], placed[i+1], k) < cfg.M_BOND, 1:length(placed)-1)

# score for a finished wall: number of layers still standing, same as finalScore in sim.js
function final_score(placed::AbstractVector, t, k, cfg::Config; slumped_at = nothing)
    s = slumped_at !== nothing ? slumped_at :
        check_slump(placed, t, k, cfg; extra_load = cfg.FINAL_LOAD)
    score = length(placed) # start from all layers, if neither failure happens this is the score
    s !== nothing && (score = min(score, s - 1))
    w = first_weak_joint(placed, k, cfg)
    w !== nothing && (score = min(score, w))
    return score
end

"""
Simple strategy to play out rest of round once k is assumed known:
build only if (1) top layer still wet enough to bond and (2) after building, every layer would
hold its load plus the final weight one turn from now. Otherwise wait.
"""
function base_policy(placed::AbstractVector, t, k, cfg::Config)
    moisture(placed[end], t, k) >= cfg.M_BOND || return :wait
    after = vcat(placed, t)
    # must survive next turn with no extra weight, and the final load test at the end of the round
    return (check_slump(after, t + 1, k, cfg) === nothing && check_slump(after, cfg.N_TURNS, k, cfg; extra_load = cfg.FINAL_LOAD) === nothing) ? :build : :wait
end

"""
Final score if, at turn t w/ layers 'placed', we take 'first_action' (:build or
:wait), then follow the base policy until the round ends. Deterministic since given k, the
physics has no randomness since noise only affects what is observed
"""
function rollout(placed::AbstractVector, t::Int, k, cfg::Config, first_action::Symbol)
    placed = copy(placed)
    action = first_action
    while true
        action == :build && push!(placed, t)  # new layer is placed at this turn
        t += 1 # everything dries one turn
        s = check_slump(placed, t, k, cfg)
        s !== nothing && return final_score(placed, t, k, cfg; slumped_at = s)
        t >= cfg.N_TURNS && return final_score(placed, t, k, cfg)
        action = base_policy(placed, t, k, cfg)
    end
end

"""
Expected final score of building now vs. waiting now, averaged over the current belief about k.
belief is one turn's entry from smc_beliefs (ks = particle vals, w = normalized weights)
"""
function q_values(placed::AbstractVector, t::Int, belief, cfg::Config)
    # w's sum to 1, so this is the expected score under the belief
    q_build = sum(w * rollout(placed, t, k, cfg, :build) for (k, w) in zip(belief.ks, belief.w))
    q_wait  = sum(w * rollout(placed, t, k, cfg, :wait)  for (k, w) in zip(belief.ks, belief.w)) # same particles, so both actions are compared on the same guesses
    return (build = q_build, wait = q_wait) # higher Q = better action under this belief
end

# softmax over two actions, dq = Q(build) - Q(wait), and 'beta' is how strongly choices
# follow value (0 = random, large = always better action). 'bias' is lean toward building
# (> 0) or not building (< 0)
p_build(dq, beta, bias) = 1 / (1 + exp(-(beta * dq + bias)))

# Belief before any observation. particles drawn from the prior, equal weights
function prior_belief(n::Int)
    ks = exp.(LOG_K_MIN .+ (LOG_K_MAX - LOG_K_MIN) .* rand(n))
    return (ks = ks, w = fill(1 / n, n))
end

"""
one human decision, ready to get scored:
- 'dq': the model's Q(build) - Q(wait) given what the player had seen so far
- 'built': whether the human built (true) or waited/poked (false)
"""
struct Decision
    round::Int
    t::Int
    dq::Float64
    built::Bool
end

"""
Turn one logged round into a list of Decisions, one per action the participant took
For each action, rebuild what the player knew right before choosing, and score build vs. wait from there:
  - true_k = false: belief is the SMC belief (cognitive model, player has to learn k)
  - true_k = true: belief is the true k with weight 1 (an ideal player who already knows k),
                   useful as a baseline to compare against
"""
function decisions(round; true_k::Bool = false, n_particles::Int = 100)
    cfg = Config(round[:cfg])
    steps = replay(round)
    beliefs = true_k ? nothing : smc_beliefs(steps, cfg; n_particles) # run SMC once for the whole round, then index into it
    out = Decision[]
    for (i, s) in enumerate(steps)
        # action i was chosen after seeing turns 1..i-1, so use beliefs[i-1]
        # action 1 came before any observation, so it uses the prior since smc_beliefs has no entry for it
        belief = true_k ? (ks = [Float64(round[:k])], w = [1.0]) :
                 i == 1 ? prior_belief(n_particles) : beliefs[i-1]
        q = q_values(s.placed_before, s.t_before, belief, cfg) # wall + turn as they were before the action
        push!(out, Decision(Int(round[:roundIndex]), s.t_before, q.build - q.wait, s.action == :build))
    end
    return out
end

# log likelihood of the human's choices given beta and bias: how probable the model finds
# what they actually did. log P(build) for builds, log P(not build) for waits/pokes, summed over decisions
loglik(ds::Vector{Decision}, beta, bias) = sum(d.built ? log(p_build(d.dq, beta, bias)) : log(1 - p_build(d.dq, beta, bias)) for d in ds)

# find beta and bias that best explain the choices (max likelihood) by trying every pair on a grid,
# returns the best pair and its log likelihood
function fit(ds::Vector{Decision}; betas = 0:0.1:10, biases = -5:0.1:5)
    best = (beta = 0.0, bias = 0.0, loglik = -Inf) # -Inf so the first pair tried always wins
    for b in betas, c in biases
        ll = loglik(ds, b, c)
        ll > best.loglik && (best = (beta = b, bias = c, loglik = ll)) # keep the pair if it beats the best so far
    end
    return best
end
