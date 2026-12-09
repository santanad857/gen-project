// game.js: UI for the Wet Wall game. All physics lives in sim.js; this file only
// draws the wall, turns clicks into actions, and sends each finished round's log.

import {
    CONFIG, makeRng, newRound, step, positions, checkSlump, finalScore, exportLog, stiffness,
} from './sim.js';

// Paste the Google Apps Script web app URL here (ends in /exec).
const SCRIPT_URL = 'PASTE_YOUR_APPS_SCRIPT_URL_HERE';

// Fixed round list, identical for every player. Index 0 is practice.
// k values span the range where the tuning showed the best schedule changes with k.
const ROUNDS = [
    { k: 0.11, practice: true },
    { k: 0.13 }, { k: 0.04 }, { k: 0.25 }, { k: 0.09 }, { k: 0.18 }, { k: 0.06 },
];

// ---------- firmness thresholds (derived from CONFIG so they stay correct if constants change) ----------
// Slump rule: a layer fails when load / firmness > C_MAX, so it holds n layers iff firmness >= n * LAYER_W / C_MAX.
const PER_LAYER = CONFIG.LAYER_W / CONFIG.C_MAX;                 // firmness needed per layer resting on it (4)
// Bond rule: building on a layer is weak when its moisture < M_BOND, i.e. firmness > stiffness(M_BOND).
const TOO_DRY = stiffness(CONFIG.M_BOND, CONFIG);                  // top layer too dry to build on above this (9.7)
const FINAL_LAYERS = CONFIG.FINAL_LOAD / CONFIG.LAYER_W;            // final weight, in layers (1)

const fmt = x => (Number.isInteger(x) ? String(x) : x.toFixed(1));

function fillRuleText() {
    const set = (cls, text) => document.querySelectorAll('.' + cls).forEach(el => { el.textContent = text; });
    set('sMin', fmt(CONFIG.S_MIN));
    set('sMax', fmt(CONFIG.S_MAX));
    set('nTurns', String(CONFIG.N_TURNS));
    set('perLayer', fmt(PER_LAYER));
    set('perLayer2', fmt(2 * PER_LAYER));
    set('perLayer3', fmt(3 * PER_LAYER));
    set('tooDry', fmt(TOO_DRY));
    set('finalLayers', FINAL_LAYERS === 1 ? 'one extra layer' : `${fmt(FINAL_LAYERS)} extra layers`);
    document.getElementById('guide').innerHTML =
        `<b>Holds 1 layer:</b> ${fmt(PER_LAYER)}+ &nbsp;·&nbsp; <b>2:</b> ${fmt(2 * PER_LAYER)}+ &nbsp;·&nbsp; ` +
        `<b>3:</b> ${fmt(3 * PER_LAYER)}+ &nbsp;·&nbsp; <b>4:</b> ${fmt(4 * PER_LAYER)}+<br>` +
        `<b>Too dry to build on:</b> above ${fmt(TOO_DRY)} &nbsp;·&nbsp; final weight = ${fmt(FINAL_LAYERS)} extra layer`;
}

/** Practice-round helper: what a firmness reading means under the rules (reading is noisy, so "about"). */
function interpretPoke(firmness, isTop) {
    const holds = Math.max(0, Math.floor(firmness / PER_LAYER));
    const holdText = holds === 0 ? "can't hold any layers yet" : `can hold about ${holds} layer${holds === 1 ? '' : 's'}`;
    const bondText = isTop ? (firmness < TOO_DRY ? 'still OK to build on' : 'too dry to build on') : null;
    return bondText ? `${holdText}; ${bondText}` : holdText;
}

// ---------- session ----------
const playerId = (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2)).slice(0, 8);
let nickname = '';
let roundIdx = 0;
let state = null;          // sim.js State for the current round
let rng = null;
let shownY = [];           // heights currently drawn (last observation)
let shownAt = 0;           // performance.now() when the current observation was drawn
let busy = false;
let totalScore = 0;
let sendFailures = 0;
const allLogs = [];

// ---------- DOM ----------
const $ = id => document.getElementById(id);
const canvas = $('wall');
const ctx = canvas.getContext('2d');

function show(sectionId) {
    for (const id of ['intro', 'game', 'result', 'done']) $(id).classList.toggle('hidden', id !== sectionId);
}

// ---------- drawing ----------
const WALL_X0 = 150, WALL_X1 = 430, GROUND = 535;

function unitPx(nLayers) {
    // Fixed scale while the wall is short so sag looks the same size from turn to turn;
    // shrinks only if the wall would run off the top.
    return Math.min(56, (GROUND - 20) / (nLayers + 0.5));
}

/** Returns [{bottomPx, topPx}] for each layer, from the observed heights. */
function layerRects(ys) {
    const u = unitPx(ys.length);
    return ys.map((y, i) => {
        const prev = i === 0 ? 0 : ys[i - 1];
        return { bottomPx: GROUND - prev * u, topPx: GROUND - y * u };
    });
}

function draw(highlight = -1) {
    const ys = shownY;
    const u = unitPx(ys.length);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // ground
    ctx.fillStyle = '#d9d0c3';
    ctx.fillRect(0, GROUND, canvas.width, canvas.height - GROUND);

    // dashed guide lines at uncompressed heights (where each layer's top would be with no squish)
    ctx.strokeStyle = '#b8b0a4';
    ctx.setLineDash([6, 6]);
    ctx.lineWidth = 1;
    for (let i = 1; i <= ys.length; i++) {
        const py = GROUND - i * CONFIG.LAYER_H * u;
        ctx.beginPath(); ctx.moveTo(WALL_X0 - 30, py); ctx.lineTo(WALL_X1 + 30, py); ctx.stroke();
    }
    ctx.setLineDash([]);

    // layers
    const rects = layerRects(ys);
    rects.forEach((r, i) => {
        const failed = state && state.slumpedAt === i;
        ctx.fillStyle = failed ? '#c96a5e' : (i === highlight ? '#c99b76' : '#b9835a');
        ctx.strokeStyle = '#7d5434';
        ctx.lineWidth = 2;
        ctx.fillRect(WALL_X0, r.topPx, WALL_X1 - WALL_X0, r.bottomPx - r.topPx);
        ctx.strokeRect(WALL_X0, r.topPx, WALL_X1 - WALL_X0, r.bottomPx - r.topPx);
        // label
        ctx.fillStyle = '#6b665f';
        ctx.font = '16px -apple-system, Segoe UI, sans-serif';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(`Layer ${i + 1}`, WALL_X0 - 40, (r.topPx + r.bottomPx) / 2);
    });
}

function canvasPoint(evt) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: (evt.clientX - rect.left) * (canvas.width / rect.width),
        y: (evt.clientY - rect.top) * (canvas.height / rect.height),
    };
}

function layerAt(pt) {
    if (pt.x < WALL_X0 - 120 || pt.x > WALL_X1 + 40) return -1;   // allow tapping the label too
    const rects = layerRects(shownY);
    return rects.findIndex(r => pt.y >= r.topPx && pt.y <= r.bottomPx);
}

// ---------- HUD ----------
function updateHud() {
    const r = ROUNDS[roundIdx];
    const realCount = ROUNDS.length - 1;
    $('roundLabel').textContent = r.practice ? 'Practice round' : `Round ${roundIdx} of ${realCount}`;
    $('turnLabel').textContent = `Turn ${state.t} / ${CONFIG.N_TURNS}`;
    const disabled = busy || state.over;
    $('buildBtn').disabled = disabled;
    $('waitBtn').disabled = disabled;
}

// ---------- round flow ----------
function startRound(idx) {
    roundIdx = idx;
    const r = ROUNDS[idx];
    state = newRound(r.k, idx, CONFIG);
    rng = makeRng();
    shownY = positions(state.layers, state.t, state.k, CONFIG); // one unloaded layer: no information yet
    $('pokes').innerHTML = '';
    busy = false;
    show('game');
    draw();
    updateHud();
    shownAt = performance.now();
}

function act(action) {
    if (busy || !state || state.over) return;
    busy = true;
    const ms = Math.round(performance.now() - shownAt);
    const res = step(state, action, CONFIG, rng, ms);
    state = res.state;
    shownY = res.obs.y;

    if (action.type === 'poke') {
        const li = document.createElement('li');
        let text = `Turn ${state.t}: poked Layer ${action.layer + 1} → firmness ${res.obs.poke.toFixed(1)}`;
        if (ROUNDS[roundIdx].practice) {
            const isTop = action.layer === state.layers.length - 1;
            // interpret the same rounded number the player sees, so "4.0" never reads as below 4
            text += ` (${interpretPoke(Number(res.obs.poke.toFixed(1)), isTop)})`;
        }
        li.textContent = text;
        $('pokes').prepend(li);
    }

    draw(action.type === 'poke' ? action.layer : -1);
    updateHud();
    shownAt = performance.now();

    if (state.over) {
        setTimeout(endRound, 900);   // let them see the final wall
    } else {
        busy = false;
        updateHud();
    }
}

function explain(st, score) {
    const lines = [];
    if (st.slumpedAt >= 0) {
        lines.push(`<span class="bad">The wall slumped.</span> Layer ${st.slumpedAt + 1} was too wet to hold the weight above it.`);
    } else {
        const finalSlump = checkSlump(st.layers, st.t, st.k, CONFIG, CONFIG.FINAL_LOAD);
        if (finalSlump >= 0) lines.push(`<span class="bad">The final weight squashed Layer ${finalSlump + 1}.</span> It was still too wet.`);
    }
    const weak = st.weakBond.findIndex(w => w === true);
    if (weak >= 0) lines.push(`<span class="bad">Weak joint:</span> Layer ${weak + 2} was built on Layer ${weak + 1} after it had already dried out, so everything above Layer ${weak + 1} fell off.`);
    if (!lines.length) lines.push('Everything held!');
    lines.push(`<b>Score: ${score} layer${score === 1 ? '' : 's'} standing.</b>`);
    return lines.join('<br><br>');
}

async function sendLog(payload) {
    allLogs.push(payload);
    try { localStorage.setItem('wetwall_logs', JSON.stringify(allLogs)); } catch (_) { /* storage unavailable */ }
    if (SCRIPT_URL.startsWith('PASTE_')) { console.warn('SCRIPT_URL not set; log kept locally', payload); return; }
    try {
        // text/plain + no-cors avoids a CORS preflight, which Apps Script does not answer
        await fetch(SCRIPT_URL, { method: 'POST', mode: 'no-cors', headers: { 'Content-Type': 'text/plain' }, body: JSON.stringify(payload) });
    } catch (err) {
        sendFailures++;
        console.error('send failed', err);
    }
}

function endRound() {
    const r = ROUNDS[roundIdx];
    const score = finalScore(state, CONFIG);
    if (!r.practice) totalScore += score;

    const payload = JSON.parse(exportLog(state, score, playerId, roundIdx, CONFIG));
    payload.nickname = nickname;
    payload.practice = !!r.practice;
    payload.clientTime = new Date().toISOString();
    sendLog(payload);

    $('resultTitle').textContent = r.practice ? 'Practice round over' : `Round ${roundIdx} over`;
    $('resultText').innerHTML = explain(state, score);
    const last = roundIdx === ROUNDS.length - 1;
    $('nextBtn').textContent = r.practice ? 'Start the real rounds' : (last ? 'Finish' : 'Next round');
    show('result');
}

function finish() {
    const realCount = ROUNDS.length - 1;
    $('doneText').innerHTML = `Your total across ${realCount} rounds: <b>${totalScore} layers</b>.`;
    $('sendStatus').textContent = SCRIPT_URL.startsWith('PASTE_')
        ? `Test mode: SCRIPT_URL is not set, so results were only saved in this browser. Player ID: ${playerId}`
        : sendFailures
            ? `Some results didn't send (${sendFailures}). Please screenshot this and send it to David: ${playerId}`
            : `Your results were sent. Player ID: ${playerId}`;
    show('done');
}

// ---------- events ----------
fillRuleText();
$('startBtn').addEventListener('click', () => {
    nickname = $('nickname').value.trim();
    startRound(0);
});
$('buildBtn').addEventListener('click', () => act({ type: 'build' }));
$('waitBtn').addEventListener('click', () => act({ type: 'wait' }));
canvas.addEventListener('pointerup', evt => {
    const i = layerAt(canvasPoint(evt));
    if (i >= 0) act({ type: 'poke', layer: i });
});
$('nextBtn').addEventListener('click', () => {
    if (roundIdx === ROUNDS.length - 1) finish();
    else startRound(roundIdx + 1);
});