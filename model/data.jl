# purpose of this file is to load logged rounds and replay them,
# so that we know which layers existed and what the player saw

using JSON3

# takes in a TSV and parses the 'json' column of each row
# returns a vector of rounds
function load_rounds(path::AbstractString)
    lines = filter(!isempty, readlines(path))
    header = split(lines[1], '\t')
    col = findfirst(==("json"), header)
    col === nothing && error("no `json` column in $path")
    rounds = []
    for line in lines[2:end]
        raw = split(line, '\t')[col]
        # Some exports wrap the cell in quotes and double the inner quotes; undo that.
        if startswith(raw, '"') && endswith(raw, '"')
            raw = replace(raw[2:end-1], "\"\"" => "\"")
        end
        push!(rounds, JSON3.read(raw))
    end
    return rounds
end

struct Step
    t_before::Int # turn when the player chose
    placed_before::Vector{Int} # num layers existing when they chose
    action::Symbol # build, wait, or poke
    poke_layer::Union{Int,Nothing} # which layer was poked (1-based) or 'nothing'
    t::Int # the turn after the action
    placed::Vector{Int} # layers afer the action
    y::Vector{Float64} # observed noisy heights at turn t
    poke::Union{Float64,Nothing} # observed noisy firmness reading or 'nothing'
end

# rebuild the round from its log, mirroring sim.js 'step'
# yields Step structs, one per action the player took.
function replay(round)
    placed = [0] # every round starts with one fresh layer, placed at turn 0
    steps = Step[]
    for entry in round[:log]
        t_after = Int(entry[:t])
        t_before = t_after - 1
        before = copy(placed)
        kind = Symbol(entry[:action][:type])
        poke_layer = nothing
        if kind == :build
            push!(placed, t_before) # the new layer is placed at the turn it was built
        elseif kind == :poke
            poke_layer = Int(entry[:action][:layer]) + 1 # JS counted from 0
        end
        obs = entry[:obs]
        y = Float64.(collect(obs[:y]))
        poke = haskey(obs, :poke) ? Float64(obs[:poke]) : nothing
        push!(steps, Step(t_before, before, kind, poke_layer, t_after, copy(placed), y, poke))
    end
    return steps
end
