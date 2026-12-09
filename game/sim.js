// sim.js is the physics for the moisture wall game. This is pure plumbing, and the Gen
// model must reproduce the noiseless ness parts of this file.

/**
 * Game constants. S_MAX, C_MAX, and M_BOND were tuned with AI by brute-forcing every build schedule
 * such that the best schedule changes with k
 * @typedef {Object} Config
 * @property {number} N_TURNS Turns per round
 * @property {number} LAYER_H Uncompressed height of one layer
 * @property {number} LAYER_W Weight one layer exerts on every layer below it
 * @property {number} S_MIN Stiffness of a fully wet layer (moisture = 1)
 * @property {number} S_MAX Stiffness of a fully dry layer (moisture = 0)
 * @property {number} C_MAX maximum compression, a layer slumps if its compression exceeds this.
 * @property {number} M_BOND min moisutre you need for a good bond, building on a layer with moisture below this makes a weak bond.
 * @property {number} FINAL_LOAD Extra weight placed on top during the final load test
 * @property {number} OBS_SD Std. dev. of Gaussian noise on observed layer heights.
 * @property {number} POKE_SD Std. dev. of Gaussian noise on a poke's stiffness reading.
 */

export const CONFIG = {
    N_TURNS: 15, LAYER_H: 1.0, LAYER_W: 1.0, S_MIN: 1.0, S_MAX: 30.0,
    C_MAX: 0.25, M_BOND: 0.7, FINAL_LOAD: 1.0, OBS_SD: 0.02, POKE_SD: 0.5,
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
 * @property {number} seed seed round identifier, logged for bookkeeping
 * @property {Array<{t:number, action:Action, obs:Obs, ms:number}>} log One entry per step
 */


/**
 * Calculate the moisture for a given layer. Layers start fully wet and dry exponentially
 * at the round's hidden rate k
 * @param {Layer} layer the layer for which the moisture will be calculated.
 * @param {number} t the current turn, t >= layer.placed
 * @param {number} k the drying rate per turn, k > 0
 * @returns {number} Moisuture in (0, 1]
 */

export function moisture(layer, t, k) {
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
    let compression = []
    for (let i = 0; i < layers.length; i++) {
        let load_i = cfg.LAYER_W * (layers.length - 1 - i) + extraLoad
        let stiffness_i = stiffness(moisture(layers[i], t, k), cfg)
        compression.push(load_i / stiffness_i)
    }
    return compression
}

/**
 * noiseless top height of every layer. This is the function the
 * Julia model must reproduce, it is the mean of the likelihood P(obs | k).
 * @param {Layer[]} layers Bottom to top.
 * @param {number}  t Current turn
 * @param {number}  k Drying rate
 * @param {Config}  cfg
 * @returns {number[]} top height of each layer
 */
export function positions(layers, t, k, cfg) {
    let all_compressions = compressions(layers, t, k, cfg)
    let y = []
    let curr_sum = 0
    for (let i = 0; i < layers.length; i++) {
        curr_sum += cfg.LAYER_H - all_compressions[i]
        y.push(curr_sum)
    }
    return y
}

/**
 * detect structural failure (a layer squashed past its limit).
 * @param {Layer[]} layers Bottom to top.
 * @param {number}  t Current turn.
 * @param {number}  k Drying rate.
 * @param {Config}  cfg
 * @param {number}  [extraLoad=0]  Additional weight on top.
 * @returns {number} Index of the lowest layer whose compression exceeds C_MAX, or -1 if none.
 */
export function checkSlump(layers, t, k, cfg, extraLoad = 0) {
    let all_compressions = compressions(layers, t, k, cfg, extraLoad)
    return all_compressions.findIndex(c => c > cfg.C_MAX)
}

/**
 * Random number source for observation noise. Uses Math.random (not seeded):
 * every observation is logged, so the Julia model never needs to regenerate
 * the noise, and comparisons across players rely on the fixed k per round.
 * Kept as an object so step() does not depend on where randomness comes from.
 * @param {number} [seed] Ignored; kept so callers do not need to change.
 * @returns {{uniform: () => number, normal: (mu: number, sd: number) => number}}
 *   uniform() returns a float in [0, 1); normal(mu, sd) returns a Gaussian
 *   draw via the Box–Muller transform. Box-Muller takes two independent uniform samples,
 *   and generates one standard normal, used because JS has no built-in Gaussian sampler 
 *   and this is exact, not an approximation.
 */
export function makeRng(seed) {
    const uniform = Math.random
    const normal = (mu, sd) =>
        mu + sd * Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform())
    return { uniform, normal }
}

/**
 * initial state for one round (a single fresh layer at turn 0).
 * @param {number} k True drying rate for this round (hidden from the player).
 * @param {number} seed  seed round identifier
 * @param {Config} cfg
 * @returns {State} inital state
 */
export function newRound(k, seed, cfg) {
    return {
        t: 0,
        layers: [{ placed: 0 }],
        weakBond: [],
        over: false,
        slumpedAt: -1,
        k,
        seed,
        log: []
    }
}

/**
 * advance the game by one turn given the player's action.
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
 * @param {{uniform: Function, normal: Function}} rng  From makeRng(), shared across the round.
 * @param {number} [ms=0]  Milliseconds the player took to choose (response time).
 * @returns {{state: State, obs: Obs}} The new state and what the player observes.
 */
export function step(state, action, cfg, rng, ms = 0) {
    if (state.over) throw new Error('step() called on a finished round')
    const s = structuredClone(state) // never mutate the input

    if (action.type === 'build') {
        const top = s.layers.length - 1
        const m = moisture(s.layers[top], s.t, s.k)
        s.weakBond[top] = m < cfg.M_BOND
        s.layers.push({ placed: s.t })
    } else if (action.type === 'poke') {
        const i = action.layer
        if (!Number.isInteger(i) || i < 0 || i >= s.layers.length) {
            throw new Error(`invalid poke layer: ${i}`)
        }
    } else if (action.type !== 'wait') {
        throw new Error(`unknown action type: ${action.type}`)
    }

    s.t += 1

    s.slumpedAt = checkSlump(s.layers, s.t, s.k, cfg)
    if (s.slumpedAt >= 0) s.over = true

    const obs = {
        y: positions(s.layers, s.t, s.k, cfg).map(y => y + rng.normal(0, cfg.OBS_SD)),
    }
    if (action.type === 'poke') {
        const trueS = stiffness(moisture(s.layers[action.layer], s.t, s.k), cfg)
        obs.poke = trueS + rng.normal(0, cfg.POKE_SD)
    }

    if (s.t >= cfg.N_TURNS) s.over = true

    s.log.push({ t: s.t, action: { ...action }, obs, ms })
    return { state: s, obs }
}

/**
 * score a finished round: the number of layers still standing at the end
 * Two kinds of failure can knock layers off, and the score is whichever
 * leaves fewer layers standing:
 *   1. Slump (too wet): Use the slump from play if there was one (slumpedAt);
 *      otherwise put FINAL_LOAD on top and check again. If layer i slumps, layers 
 *      0..i-1 survive, so this limit is i. (Slump at layer 0 --> 0)
 *   2. Weak bond (too dry): If the lowest weak joint is weakBond[i], the joint 
 *      between layers i and i+1, then layers 0..i survive, so this limit is i + 1 
 *      (layer 0 counts as 1).
 *   score = min(slump limit, weak-bond limit). A failure type that never happens sets
 *   no limit, so if neither happened, score = layers.length 
 * @param {State}  state  A state with over === true.
 * @param {Config} cfg
 * @returns {number} Integer score in [0, layers.length].
 */
export function finalScore(state, cfg) {
    let score = state.layers.length
    const slump = state.slumpedAt >= 0
        ? state.slumpedAt
        : checkSlump(state.layers, state.t, state.k, cfg, cfg.FINAL_LOAD)
    if (slump >= 0) score = Math.min(score, slump) // layers below the failure survive
    const weak = state.weakBond.findIndex(w => w === true)
    if (weak >= 0) score = Math.min(score, weak + 1) // layers 0..weak survive
    return score
}

/**
 * Purpose: serialize one finished round for data collection (sent to the
 *   Google Sheet) and for replay in Julia.
 * @param {State}  state       Finished round.
 * @param {number} score       From finalScore.
 * @param {string} playerId    Anonymous participant ID.
 * @param {number} roundIndex  Position of this round in the fixed round list.
 * @param {Config} cfg config the round was played with
 * @returns {string} JSON string: { playerId, roundIndex, seed, k, cfg, score, layers, weakBond, slumpedAt, log }.
 */
export function exportLog(state, score, playerId, roundIndex, cfg) {
    return JSON.stringify({
        playerId, roundIndex, seed: state.seed, k: state.k, cfg, score,
        layers: state.layers, weakBond: state.weakBond, slumpedAt: state.slumpedAt,
        log: state.log,
    })
}
