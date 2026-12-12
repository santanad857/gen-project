# this file builds the data for the neural network comparison model. 
#   1. features: turns what a player can see at a decision into a fixed-length vector. Used for
#      both simulated training games and real human decisions, so the network sees human
#      situations the exact same way it saw training ones
#   2. simulated games: k drawn from the same prior as the Gen model, played with a mix of
#      sensible and random moves (so the network sees many kinds of walls), with noisy
#      observations generated the same way as sim.js. Each decision is labelled with the best
#      action under the true k
#
# writes results/nn_train.csv and results/nn_human.csv
# run from the repo root:  julia --project=. scripts/nn_data.jl data/raw_export.tsv

include("../model/clean.jl")
include("../model/planner.jl")
using Random, Printf

# features only describe the bottom 6 layers since taller walls are rare
const MAX_LAYERS = 6

"""
Turn what the player can see right before choosing into a fixed-length vector of numbers,
the input to the network. Every vector has the same length (3 + 2*MAX_LAYERS + 4) no matter
how tall the wall is, missing layers are filled with 0.
- 'placed_before': turn each layer was placed, bottom to top
- 't_before': turn when the player is choosing
- 'last_y': observed noisy heights from the latest turn, or 'nothing' before the first turn
- 'pokes': (turn, layer, reading) for every poke so far, layer is 1-based
- 'cfg': game constants
Returns a vector of floats, in the same order as FEATURE_NAMES:
  - turn as a fraction of the round, number of layers, age of the top layer
  - age of each of the bottom MAX_LAYERS layers
  - how squashed each of the bottom MAX_LAYERS layers looked in the latest observation
  - the latest poke: whether there was one, its reading, how many turns ago, and whether
    the poked layer is the current top
"""
function features(placed_before, t_before, last_y, pokes, cfg::Config)
    n = length(placed_before)
    f = Float64[t_before / cfg.N_TURNS, n, t_before - placed_before[end]]

    # age of each layer = turns since it was placed, 0 if the layer doesn't exist
    for j in 1:MAX_LAYERS
        push!(f, j <= n ? t_before - placed_before[j] : 0.0)
    end

    # squash of each layer = LAYER_H minus its observed thickness, so this is its compression
    # plus noise. y is the height of each layer's top, so thickness is the gap to the layer below
    for j in 1:MAX_LAYERS
        if last_y !== nothing && j <= min(n, length(last_y))
            below = j == 1 ? 0.0 : last_y[j-1] # the bottom layer sits on the ground (height 0)
            push!(f, cfg.LAYER_H - (last_y[j] - below))
        else
            push!(f, 0.0) # no observation yet, or the layer doesn't exist
        end
    end

    # only the most recent poke is used, earlier ones are dropped
    if isempty(pokes)
        append!(f, [0.0, 0.0, 0.0, 0.0])
    else
        (pt, pl, pv) = pokes[end] # poke turn, poked layer, reading
        append!(f, [1.0, pv, t_before - pt, pl == n ? 1.0 : 0.0])
    end
    return f
end

# column names for the vector from 'features', in the same order
const FEATURE_NAMES = vcat(["turn_frac", "n_layers", "top_age"],
                           ["age_$j" for j in 1:MAX_LAYERS],
                           ["squash_$j" for j in 1:MAX_LAYERS],
                           ["has_poke", "poke_value", "poke_turns_ago", "poke_is_top"])

"""
Features for every decision in one logged human round, using the same timing as the planner:
action i is chosen after seeing turns 1..i-1, so a turn's observation only shows up in the
features of the next decision.
- 'round': one logged round from load_rounds/clean_rounds
Returns a vector with one feature vector per action the player took, in order
"""
function human_features(round)
    cfg = Config(round[:cfg])
    rows = Vector{Vector{Float64}}()
    last_y = nothing # nothing has been observed before the first action
    pokes = Tuple{Int,Int,Float64}[]
    for s in replay(round)
        # features first, so they only include what was seen before this action
        push!(rows, features(s.placed_before, s.t_before, last_y, pokes, cfg))
        # then record this turn's observation so the next decision can see it
        last_y = s.y
        s.poke !== nothing && push!(pokes, (s.t, s.poke_layer, s.poke))
    end
    return rows
end

"""
Play one simulated round with a random k and record a training example at every decision.
The move actually played is the base policy under the true k 60% of the time, otherwise a
random build (15%), wait (12%), or poke of a random layer (13%), so the training data covers
both good and bad play. Observations get the same noise as sim.js 'step'.
- 'cfg': game constants
- 'rng': random number generator, shared across games so the whole dataset is reproducible
Returns (X, y):
  - X: one feature vector per decision, from 'features'
  - y: one label per decision, 1 if building beats waiting under the true k (the knows-k
       planner's preference), otherwise 0
"""
function simulate_training_game(cfg::Config, rng)
    # draw k from the same log-uniform prior as round_model
    k = exp(LOG_K_MIN + (LOG_K_MAX - LOG_K_MIN) * rand(rng))
    placed = [0] # every round starts with one fresh layer, placed at turn 0
    t = 0
    last_y = nothing
    pokes = Tuple{Int,Int,Float64}[]
    X = Vector{Vector{Float64}}()
    y = Int[]
    while t < cfg.N_TURNS
        push!(X, features(placed, t, last_y, pokes, cfg))

        # label: what the knows-k planner would choose here.
        # ties count as don't build, since building gains nothing
        qb = rollout(placed, t, k, cfg, :build)
        qw = rollout(placed, t, k, cfg, :wait)
        push!(y, qb > qw ? 1 : 0)

        # pick the move actually played in this simulated game (not necessarily the label)
        u = rand(rng)
        action, poke_layer = if u < 0.6
            (base_policy(placed, t, k, cfg), nothing)
        elseif u < 0.75
            (:build, nothing)
        elseif u < 0.87
            (:wait, nothing)
        else
            (:poke, rand(rng, 1:length(placed)))
        end

        # advance the game, same order as sim.js 'step'
        action == :build && push!(placed, t) # new layer is placed at the turn it was built
        t += 1 # everything dries one turn
        # noisy heights of every layer, like obs.y in sim.js
        yobs = positions(placed, t, k, cfg) .+ cfg.OBS_SD .* randn(rng, length(placed))
        if action == :poke
            # noisy firmness of the poked layer, like obs.poke in sim.js
            reading = stiffness(moisture(placed[poke_layer], t, k), cfg) + cfg.POKE_SD * randn(rng)
            push!(pokes, (t, poke_layer, reading))
        end
        last_y = yobs
        check_slump(placed, t, k, cfg) !== nothing && break # a slump ends the round
    end
    return X, y
end

# only runs when this file is run directly, not when it's included from another file
if abspath(PROGRAM_FILE) == @__FILE__
    path = length(ARGS) >= 1 ? ARGS[1] : "data/raw_export.tsv"
    rounds, _ = clean_rounds(path)
    cfg = Config(rounds[1][:cfg]) # every round uses the same constants, so take the first
    rng = MersenneTwister(966) # fixed seed so the training data is the same every run
    mkpath("results")

    # training data: 4000 simulated games, one row per decision, features + label
    open("results/nn_train.csv", "w") do io
        println(io, join(vcat(FEATURE_NAMES, "label"), ","))
        for _ in 1:4000
            X, y = simulate_training_game(cfg, rng)
            for (x, l) in zip(X, y)
                println(io, join(vcat([@sprintf("%.5f", v) for v in x], string(l)), ","))
            end
        end
    end

    # human data: one row per real decision, who/when + whether they built + features.
    # replay and human_features both go action by action, so zip lines them up
    open("results/nn_human.csv", "w") do io
        println(io, join(vcat(["player", "round", "t", "built"], FEATURE_NAMES), ","))
        for r in rounds
            for (s, x) in zip(replay(r), human_features(r))
                println(io, join(vcat([String(r[:playerId]), string(r[:roundIndex]), string(s.t_before),
                                       string(Int(s.action == :build))],
                                      [@sprintf("%.5f", v) for v in x]), ","))
            end
        end
    end
    println("wrote results/nn_train.csv and results/nn_human.csv")
end
