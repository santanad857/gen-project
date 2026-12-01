// sim.js is the physics for the moisture wall game. This is pure plumbing, and the Gen
// model must reproduce the noiseless ness parts of this file.

/**
 * Game constants. These values should be tuned to
 * @typedef {Object} Config
 * @property {number} N_TURNS Turns per round
 * @property {number} LAYER_H Uncompressed height of one layer
 * @property {number} LAYER_W Weight one layer exerts on every layer below it
 * @property {number} S_MIN Stiffness of a fully wet layer (moisture = 1)
 * @property {number} S_MAX Stiffness of a fully dry layer (moisture = 0)
 * @property {number} C_MAX maximum compression, a layer slumps if its compression exceeds this.
 * @property {number} M_BOND maximum of a bond, building on a layer with moisture below this makes a weak bond.
 * @property {number} FINAL_LOAD Extra weight placed on top during the final load test
 * @property {number} OBS_SD Std. dev. of Gaussian noise on observed layer heights.
 * @property {number} POKE_SD Std. dev. of Gaussian noise on a poke's stiffness reading.
 */

export const CONFIG = {
  N_TURNS: 15, LAYER_H: 1.0, LAYER_W: 1.0, S_MIN: 1.0, S_MAX: 20.0,
  C_MAX: 0.25, M_BOND: 0.3, FINAL_LOAD: 1.0, OBS_SD: 0.02, POKE_SD: 0.5,
};

/**
 * @typedef {Object} Layer
 * @property {number} placed Turn number at which this layer was placed
 */

/**
 * @typedef {Object} Action
 * @property {'build'|'wait'|'poke'} type
 * @property {number} [layer] Optional, index (0 = bottom) of the layer to poke, required iff type === 'poke'.
 */

/**
 * @typedef {Object} Obs
 * @property {number[]} y Noisy top height of each layer, bottom to top
 * @property {number} [poke] Noisy stiffness reading of the poked layer (only on poke turns)
 */

/**
 * @typedef {Object} State
 * @property {number} t Current turn (0 at round start).
 * @property {Layer[]} layers Layers ordered bottom to top
 * @property {boolean[]} weakBond weakBond[i] describes the joint between layers i and i+1
 * @property {boolean} over True once the round has ended (slump or turn limit)
 * @property {number} slumpedAt Index of the lowest failed layer, or -1 if no slump
 * @property {number} k True (hidden) drying rate for this round.
 * @property {number} seed RNG seed for this round.
 * @property {Array<{t:number, action:Action, obs:Obs, ms:number}>} log One entry per step
 */


/**
 * Calculate the moisture for a given layer. Layers start fully wet and dry exponentially
 * at the round's hidden rate k
 * @param {number} layer the layer for which the moisture will be calculated.
 * @param {number} t the current turn, t >= layer.placed
 * @param {number} k the drying rate per turn, k > 0
 * @returns {number} Moisuture in (0, 1]
 */

export function moisture(layer, t, k){
    return Math.exp(-k * (t - layer.placed))
}

/**
 * Converts moisture into spring stiffness (wet = soft, dry = stiff).
 * @param {number} m  moisture in [0, 1].
 * @param {Config} cfg
 * @returns {number} Stiffness in [S_MIN, S_MAX]
 */
export function stiffness(m, cfg) {
    return cfg.S_MIN + (cfg.S_MAX - cfg.S_MIN) * (1 - m)
}

/**
 * how much each layer is squashed by the weight resting on it
 * (equilibrium spring model: compression = load / stiffness).
 * @param {Layer[]} layers Bottom to top
 * @param {number}  t Current turn
 * @param {number}  k Drying rate
 * @param {Config}  cfg
 * @param {number} [extraLoad=0] Additional weight on top (used by the final test).
 * @returns {number[]} Compression of each layer, bottom to top
 */
export function compressions(layers, t, k, cfg, extraLoad = 0) {
    compression = []
    for (let i = 0; i < layers.length; i++){
        load_i = cfg.LAYER_W * (layers.length - 1 - i) + extraLoad
        stiffness_i = stiffness(moisture(layers[i], t, k), cfg)
        compression.push(load_i / stiffness_i)
    }
    return compression
}


// TODO ------------------

/**
 * Purpose: noiseless top height of every layer. THIS is the function the
 *   Julia model must reproduce exactly: it is the mean of the likelihood P(obs | k).
 * @param {Layer[]} layers  Bottom to top.
 * @param {number}  t       Current turn.
 * @param {number}  k       Drying rate.
 * @param {Config}  cfg
 * @returns {number[]} y[i] = sum over j <= i of (LAYER_H - compression_j).
 */
export function positions(layers, t, k, cfg) {}

/**
 * Purpose: detect structural failure (a layer squashed past its limit).
 * @param {Layer[]} layers         Bottom to top.
 * @param {number}  t              Current turn.
 * @param {number}  k              Drying rate.
 * @param {Config}  cfg
 * @param {number}  [extraLoad=0]  Additional weight on top.
 * @returns {number} Index of the lowest layer whose compression exceeds C_MAX, or -1 if none.
 */
export function checkSlump(layers, t, k, cfg, extraLoad = 0) {}

/**
 * Purpose: initial state for one round (a single fresh layer at turn 0).
 * @param {number} k     True drying rate for this round (hidden from the player).
 * @param {number} seed  RNG seed for this round.
 * @param {Config} cfg
 * @returns {State} { t: 0, layers: [{placed: 0}], weakBond: [], over: false,
 *   slumpedAt: -1, k, seed, log: [] }
 */
export function newRound(k, seed, cfg) {}

/**
 * Purpose: advance the game by one turn given the player's action.
 *   Order of operations:
 *     1. If build: m = moisture(top layer, state.t, k); weakBond[top] = m < M_BOND;
 *        push { placed: state.t } as the new top layer.
 *     2. t += 1.
 *     3. slumpedAt = checkSlump(...); if >= 0, over = true.
 *     4. obs.y = positions(...) + normal(0, OBS_SD) per layer;
 *        if poke: obs.poke = stiffness(moisture(layer i)) + normal(0, POKE_SD).
 *     5. If t === N_TURNS, over = true.
 *     6. Append { t, action, obs, ms } to log.
 *   Must NOT mutate the input state (return a new object) so steps can be replayed.
 * @param {State}  state   Current state (must have over === false).
 * @param {Action} action  Player's choice this turn.
 * @param {Config} cfg
 * @param {{uniform: Function, normal: Function}} rng  From makeRng(state.seed), shared across the round.
 * @param {number} [ms=0]  Milliseconds the player took to choose (response time).
 * @returns {{state: State, obs: Obs}} The new state and what the player observes.
 */
export function step(state, action, cfg, rng, ms = 0) {}

/**
 * Purpose: score a finished round = height of wall that survives.
 *   - If the wall slumped during play: score = state.slumpedAt.
 *   - Otherwise run checkSlump with extraLoad = FINAL_LOAD. Score = number of
 *     layers below the first failure point (a slumped layer or the first weak
 *     bond; layers above a weak bond fall off). If nothing fails, score = layers.length.
 * @param {State}  state  A state with over === true.
 * @param {Config} cfg
 * @returns {number} Integer score in [0, layers.length].
 */
export function finalScore(state, cfg) {}

/**
 * Purpose: serialize one finished round for data collection (sent to the
 *   Google Sheet) and for replay in Julia.
 * @param {State}  state       Finished round.
 * @param {number} score       From finalScore.
 * @param {string} playerId    Anonymous participant ID.
 * @param {number} roundIndex  Position of this round in the fixed round list.
 * @returns {string} JSON string: { playerId, roundIndex, seed, k, cfg, score, log }.
 */
export function exportLog(state, score, playerId, roundIndex) {}
