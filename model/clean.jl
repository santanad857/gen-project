
# purpose of this file is to clean the raw sheet export
# Rules (decided before looking at model fits):
#   1. drop the my test sessions
#   2. drop practice rounds (round 0)
#   3. one session per person
 
include("data.jl")
 
const TEST_PLAYERS = Set(["9945b591", "03c7b4d3"])
const REPEAT_SESSIONS = Set(["2489c66c", "1965cb5d"])
 

function clean_rounds(path::AbstractString)
    all_rounds = load_rounds(path)
    keep = []
    dropped = Dict("author test" => 0, "practice" => 0, "repeat session" => 0)
    for r in all_rounds
        pid = String(r[:playerId])
        if pid in TEST_PLAYERS
            dropped["author test"] += 1
        elseif pid in REPEAT_SESSIONS
            dropped["repeat session"] += 1
        elseif r[:practice] == true
            dropped["practice"] += 1
        else
            push!(keep, r)
        end
    end
    players = unique(String(r[:playerId]) for r in keep)
    full = count(p -> count(r -> r[:playerId] == p, keep) == 6, players)
    report = (rows = length(all_rounds), kept = length(keep), dropped = dropped,
              players = length(players), complete_players = full)
    return keep, report
end