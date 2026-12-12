# file serves to recreate/port physics from the JS to julia

struct Config
    N_TURNS::Int
    LAYER_H::Float64
    LAYER_W::Float64
    S_MIN::Float64
    S_MAX::Float64
    C_MAX::Float64
    M_BOND::Float64
    FINAL_LOAD::Float64
    OBS_SD::Float64
    POKE_SD::Float64
end

# build Config from 'cfg' object in a data log
Config(c) = Config(
    Int(c[:N_TURNS]),
    c[:LAYER_H],
    c[:LAYER_W],
    c[:S_MIN],
    c[:S_MAX],
    c[:C_MAX],
    c[:M_BOND],
    c[:FINAL_LOAD],
    c[:OBS_SD],
    c[:POKE_SD]
)

moisture(placed, t, k) = exp(-k * (t - placed))

stiffness(m, cfg::Config) = cfg.S_MIN + (cfg.S_MAX - cfg.S_MIN) * (1 - m)

function compressions(placed::AbstractVector, t, k, cfg::Config; extra_load = 0.0)
    n = length(placed)
    # shift index since julia is 1-indexed
    return [(cfg.LAYER_W * (n - i) + extra_load) / stiffness(moisture(placed[i], t, k), cfg)
            for i in 1:n]
end

# noiseless top height of every layer
# mean of the likelihood; the heights the model expects to see for a guessed k
positions(placed::AbstractVector, t, k, cfg::Config) = cumsum(cfg.LAYER_H .- compressions(placed, t, k, cfg))

# same as JS except julia 'nothing' for "none" instead of -1
# walk list of compressions to find first slump
check_slump(placed::AbstractVector, t, k, cfg::Config; extra_load = 0.0) =
    findfirst(c -> c > cfg.C_MAX, compressions(placed, t, k, cfg; extra_load))
