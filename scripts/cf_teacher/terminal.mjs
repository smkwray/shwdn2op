/** Terminal counterfactual teacher (uu_terminal_cf_teacher_v1, uu_counterfactual_teacher_v2). Offline; no server, browser or history store.
 *
 * Source: fresh e34/e34 native games on registered training-only families. At registered root turns the acting
 * side's compared actions are each continued to GAME END under the fixed e34 continuation policy, in K sampled
 * opponent worlds x S chance/policy seeds with common random numbers across actions. Worlds come from checkpoint
 * surgery: every opponent attribute the acting player has not observed is redrawn from the monthly prior conditioned
 * on the acting player's public reveals (belief.mjs), exact opponent HP becomes the public percentage of the sampled
 * max HP, and the opponent seat receives the regenerated private request. Source truth is never an evaluated world.
 * Labels average worlds and seeds BEFORE choosing; draw A (worlds 0..K/2-1) and draw B (the rest) are independent
 * re-draws for the repeatability filter. Censored or failed continuations are retained and invalidate their state.
 * Optional `screen` config (v2): each candidate root is first screened by baseline playouts of e34's own argmax in
 * independently sampled worlds (terminal outcomes, never a critic); only roots whose baseline win rate lies in
 * [winLow, winHigh] are labelled, up to `candidatesPerLane` screened roots. Optional `label.minZ` (v2): a change or
 * confirm label also needs a pooled paired-difference z of at least minZ over the common (world, seed) cells.
 */
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';
import Showdown from 'pokemon-showdown';
import { legalChoices, familyAllowed, restoreBattle, Worker, WorkerError, Session, material, sha } from './pilot.mjs';
import { id, mean, publicHistory, sampleTeam } from './belief.mjs';
const { Battle, PRNG, Teams, TeamValidator, Dex } = Showdown;
const SIDES = ['p1', 'p2'];
const other = s => s === 'p1' ? 'p2' : 'p1';
const write = (p, x) => fs.writeFileSync(p, typeof x === 'string' ? x : JSON.stringify(x) + '\n', { flag: 'wx' });
const append = (p, x) => fs.appendFileSync(p, JSON.stringify(x) + '\n');
export const ANNOUNCE_ABILITIES = new Set(['intimidate', 'drizzle', 'drought', 'sandstream', 'snowwarning', 'pressure',
  'moldbreaker', 'teravolt', 'turboblaze', 'unnerve', 'electricsurge', 'psychicsurge', 'grassysurge', 'mistysurge', 'frisk',
  'anticipation', 'forewarn', 'download', 'trace', 'airlock', 'cloudnine', 'neutralizinggas', 'screencleaner',
  'curiousmedicine', 'hadronengine', 'orichalcumpulse', 'vesselofruin', 'swordofruin', 'tabletsofruin', 'beadsofruin',
  'supersweetsyrup', 'darkaura', 'fairyaura', 'aurabreak', 'comatose', 'slowstart', 'asoneglastrier', 'asonespectrier']);

// Moves that copy, swap or rewrite sets/abilities: the surgery cannot keep such a history consistent.
export const UNSUPPORTED_MOVES = new Set(['skillswap', 'roleplay', 'entrainment', 'worryseed', 'simplebeam', 'transform', 'mimic',
  'sketch', 'metronome', 'assist', 'copycat', 'instruct', 'mefirst', 'doodle']);

/** What the acting player has seen of `side`'s sets: belief.mjs revealedFacts, relaxed where the surgery stays exact.
 * Trick/Switcheroo are allowed (the resulting item is announced by -item); called moves ([from] tags, e.g. Sleep Talk,
 * Magic Bounce) are not set evidence; forme/details changes do not touch sets. Transform/Illusion/set-copying moves fail. */
export function publicFacts(history, side) {
  const facts = {}, aliases = {};
  const get = who => { const species = aliases[who]; if (!species) throw Error('unsupported public identity: ' + who); return facts[id(species)] ??= { species, moves: [] }; };
  for (const line of history.split('\n')) {
    const p = line.split('|'), kind = p[1], who = p[2];
    if (['replace', '-transform'].includes(kind) && who?.startsWith(side)) throw Error('unsupported history: ' + kind);
    if (['switch', 'drag'].includes(kind) && who.startsWith(side)) { aliases[who] = p[3].split(',')[0]; get(who); }
    if (kind === 'move' && who.startsWith(side)) {
      if (UNSUPPORTED_MOVES.has(id(p[3]))) throw Error('unsupported history move: ' + id(p[3]));
      const called = p.slice(4).some(x => x.startsWith('[from]'));
      const f = get(who); if (!called && !['struggle', 'recharge'].includes(id(p[3])) && !f.moves.includes(id(p[3]))) f.moves.push(id(p[3]));
    }
    if (kind === '-ability' && p.includes('[from] ability: Trace')) {
      // The tracer shows Trace; the copied ability (p[3]) belongs to the [of] mon.
      const source = p.find(x => x.startsWith('[of] '))?.slice(5);
      if (who?.startsWith(side)) get(who).ability = 'Trace';
      if (source?.startsWith(side)) get(source).ability = p[3];
      continue;
    }
    if (['-item', '-enditem', '-ability', '-terastallize'].includes(kind) && who?.startsWith(side)) get(who)[kind === '-ability' ? 'ability' : kind === '-terastallize' ? 'teraType' : 'item'] = p[3];
    if (['-activate', '-start', '-end', '-immune', '-block'].includes(kind) && who?.startsWith(side) && /^(?:ability|item): /.test(p[3] ?? ''))
      get(who)[p[3].startsWith('item:') ? 'item' : 'ability'] = p[3].replace(/^(?:ability|item): /, '');
    for (const tag of p.filter(x => /^\[from\] (?:item|ability): /.test(x))) {
      const target = p.find(x => x.startsWith('[of] '))?.slice(5) ?? who;
      if (target?.startsWith(side)) get(target)[tag.includes('item:') ? 'item' : 'ability'] = tag.replace(/^\[from\] (?:item|ability): /, '');
    }
  }
  for (const f of Object.values(facts)) if (f.moves.length > 4) throw Error('unsupported >4 revealed moves: ' + f.species);
  return facts;
}

/** Four uint16 words from a label: independent, collision-resistant simulator seeds. */
/** The lane itself must stop (signal or stop marker). Like a WorkerError, it is never recorded as a failed continuation. */
export class LaneAbort extends Error {}

export function seedWords(label) { const h = crypto.createHash('sha256').update(label).digest(); return [0, 2, 4, 6].map(i => h.readUInt16BE(i)); }
export function seedInt(label) { return crypto.createHash('sha256').update(label).digest().readUInt32BE(0) >>> 1; }
export function f32(values) { return Buffer.from(new Float32Array(values).buffer).toString('base64'); }

/** Compared root actions: e34 argmax, the most probable action of the other kind (switch vs stay), then the next most probable. */
export function comparedActions(probabilities, n = 3) {
  const order = Object.keys(probabilities).sort((a, b) => probabilities[b] - probabilities[a] || a.localeCompare(b));
  const baseline = order[0], isSwitch = x => x.startsWith('switch ');
  const out = [baseline], contrast = order.find(x => isSwitch(x) !== isSwitch(baseline));
  if (contrast) out.push(contrast);
  for (const x of order) if (out.length < n && !out.includes(x)) out.push(x);
  return { baseline, actions: out.slice(0, n) };
}

/** Prior support the acting player can already rule out from what was (not) shown publicly. Declared rules only. */
export function evidenceExclusions(P, facts) {
  const items = new Set(), abilities = new Set(), everIn = P.isActive || P.previouslySwitchedIn > 0;
  if (everIn && facts.ability === undefined) for (const a of ANNOUNCE_ABILITIES) abilities.add(a);
  if (everIn && facts.item === undefined) { items.add('airballoon'); items.add('boosterenergy'); }
  if (facts.item === undefined && P.isActive && P.activeTurns >= 1 && P.hp > 0 && P.hp < P.maxhp) { items.add('leftovers'); items.add('blacksludge'); }
  if (facts.item === undefined && facts.moves.some(m => Dex.moves.get(m).category !== 'Status')) items.add('lifeorb');
  return { items, abilities };
}

/** Prior entry for a species, falling back to its base forme (the monthly prior keys some formes by base species). */
export function priorEntry(prior, species) {
  const byId = prior.byId ??= Object.fromEntries(Object.entries(prior.data).map(([k, v]) => [id(k), v]));
  const entry = byId[id(species.name)] ?? byId[id(species.baseSpecies)];
  if (!entry) throw Error('missing prior species: ' + species.name);
  return entry;
}

/** Sample one opponent world: sampleTeam over a per-mon prior with the evidence exclusions removed. */
export function sampleWorld(side, facts, prior, rng) {
  return side.pokemon.map(P => {
    const species = Dex.species.get(P.baseSpecies.name), f = facts[id(species.name)] ?? { moves: [] };
    const entry = priorEntry(prior, species);
    const ex = evidenceExclusions(P, f), keep = (obj, bad) => Object.fromEntries(Object.entries(obj ?? {}).filter(([k]) => !bad.has(id(k))));
    const filtered = { ...entry, Items: keep(entry.Items, ex.items), Abilities: keep(entry.Abilities, ex.abilities) };
    const [set] = sampleTeam([{ species: species.name }], { [id(species.name)]: f }, { data: { [Dex.species.get(species.name).name]: filtered } }, rng);
    return { species: species.name, moves: set.moves, nature: set.nature, evs: set.evs, ivs: set.ivs, ability: set.ability, item: set.item, teraType: set.teraType };
  });
}

/** The opponent's true sets in sampleWorld's shape (identity surgery check only; never an evaluated world). */
export function truthWorld(side) {
  return side.pokemon.map(P => ({ species: P.baseSpecies.name, moves: P.baseMoveSlots.map(m => m.id), nature: P.set.nature,
    evs: { ...P.set.evs }, ivs: { ...P.set.ivs }, ability: P.baseAbility, item: P.item, teraType: P.teraType }));
}

/** Write a world into a restored battle. Revealed facts stay native (they are public); the rest is replaced. */
export function applyWorld(battle, sideId, world, facts, keepExactHp = false) {
  const side = battle.sides[sideId === 'p1' ? 0 : 1];
  for (const set of world) {
    const P = side.pokemon.find(p => p.baseSpecies.name === set.species);
    if (!P) throw Error('world species not on side: ' + set.species);
    if (P.transformed || P.illusion || P.species.id !== P.baseSpecies.id && !P.species.battleOnly) throw Error('unsupported_surgery');
    const f = facts[id(set.species)] ?? { moves: [] };
    const shared = P.getHealth().shared;
    const kept = new Map(P.baseMoveSlots.map(m => [m.id, m]));
    for (const m of f.moves) if (!kept.has(id(m))) throw Error('revealed move missing natively: ' + m);
    const slots = set.moves.map(mid => kept.get(id(mid)) ?? (move => {
      const pp = battle.calculatePP(move, move.noPPBoosts ? 0 : 3);
      return { move: move.name, id: move.id, pp, maxpp: pp, target: move.target, disabled: false, disabledSource: '', used: false };
    })(Dex.moves.get(mid)));
    P.baseMoveSlots = slots; P.moveSlots = slots.slice(); P.set.moves = slots.map(m => P.set.moves.find(x => id(x) === m.id) ?? m.id);
    if (f.item === undefined && id(set.item) !== P.item) {
      P.item = id(set.item); P.set.item = set.item; P.itemState = battle.initEffectState({ id: P.item, target: P });
      const choice = Dex.items.get(P.item).isChoice;
      if (!choice) delete P.volatiles.choicelock;
      else if (P.isActive && P.lastMove && P.activeMoveActions > 0 && !P.volatiles.choicelock)
        P.volatiles.choicelock = battle.initEffectState({ id: 'choicelock', target: P, move: P.lastMove.id });
    }
    if (f.ability === undefined && id(set.ability) !== P.baseAbility) {
      P.baseAbility = P.ability = id(set.ability); P.set.ability = set.ability;
      P.abilityState = battle.initEffectState({ id: P.ability, target: P });
    }
    if (f.teraType === undefined && !P.terastallized) {
      const tera = Dex.types.get(set.teraType);
      if (!tera.exists) throw Error('unknown tera type: ' + set.teraType);
      P.teraType = tera.name; P.set.teraType = tera.name;
      if (P.canTerastallize) P.canTerastallize = tera.name;
    }
    Object.assign(P.set, { nature: set.nature, evs: { ...set.evs }, ivs: { ...set.ivs } });
    const stats = battle.spreadModify(P.species.baseStats, P.set);
    P.baseStoredStats = stats;
    for (const s of ['atk', 'def', 'spa', 'spd', 'spe']) P.storedStats[s] = stats[s];
    const alive = P.hp > 0, sameMax = stats.hp === P.maxhp;
    P.maxhp = P.baseMaxhp = stats.hp;
    if (alive && !(keepExactHp && sameMax)) {
      // The exact HP in the sampled spread whose public display equals the observed one, nearest its midpoint.
      const [n, d] = shared.split(' ')[0].split('/').map(Number), ok = [];
      for (let hp = 1; hp <= stats.hp; hp++) { P.hp = hp; if (P.getHealth().shared === shared) ok.push(hp); }
      if (!ok.length) throw Error('public HP not reproducible');
      P.hp = ok[Math.floor(ok.length / 2)];
    }
  }
  battle.updateSpeed();
}

async function rootRequest(session, battle, s) {
  const i = s === 'p1' ? 0 : 1, req = battle.getRequests(battle.requestState)[i];
  battle.sides[i].emitRequest(req);
  await session.flush();
}

/** One continuation to game end. world=null keeps native hidden state; seed=null keeps native and seat RNG.
 * A dead or out-of-step worker (WorkerError) or a lane stop (LaneAbort) propagates: it is a lane fault, not an outcome. */
export async function continuation(root, side, choice, world, facts, seed, workers, c, limit, keepExactHp = false) {
  const start = performance.now(), queue = [], battle = restoreBattle(root.text, (type, data) => queue.push({ type, data }));
  const session = new Session(battle, workers, queue, structuredClone(root.requests), structuredClone(root.rqids));
  const choices = [];
  try {
    if (world) applyWorld(battle, other(side), world, facts, keepExactHp);
    if (seed !== null) battle.prng = new PRNG(seedWords('prng:' + seed));
    for (const s of SIDES) await workers[s].rpc('restore', seed === null ? {} : { seed: seedInt('seat:' + seed) });
    if (world) await rootRequest(session, battle, other(side));
    let decisions = 0, reply = null;
    while (!battle.ended) {
      limit();
      if (battle.turn > root.turn + c.turnCap || decisions >= c.dispatchCap) return { status: 'censored', reason: 'cap', choices, endTurn: battle.turn, decisions, seconds: (performance.now() - start) / 1000 };
      const ready = session.ready(); if (!ready.length) throw Error('No actionable continuation request');
      const p = {}; for (const s of ready) p[s] = await session.propose(s);
      // The root is this first dispatch round, not "no decision yet": the round commits p1 before p2, so testing
      // decisions === 0 per seat would drop a p2 intervention.
      const atRoot = decisions === 0 && choice !== null;
      if (atRoot) { assert.ok(Object.hasOwn(p[side].probabilities, choice), 'root choice outside mapping'); reply = p[other(side)].choice; }
      for (const s of ready) { const x = atRoot && s === side ? choice : p[s].choice; choices.push([s, battle.turn, await session.choose(s, x)]); decisions++; }
    }
    const m = material(battle, side);
    return { status: 'ok', score: m.score, reply, endTurn: battle.turn, decisions, choicesSha256: sha(JSON.stringify(choices)), choices, seconds: (performance.now() - start) / 1000 };
  } catch (e) {
    if (e instanceof WorkerError || e instanceof LaneAbort) throw e;
    return { status: 'failed', reason: String(e.message), choices, seconds: (performance.now() - start) / 1000 };
  }
  finally { battle.destroy(); }
}

function best(rows) { const a = [...rows].sort((x, y) => y.v - x.v || x.a.localeCompare(y.a)); return a.length > 1 && a[0].v - a[1].v > 1e-12 ? a[0].a : null; }
/** Paired difference of `a` minus `b` over common (world, seed) cells: mean, sample sd, z = mean / (sd / sqrt(n)). */
export function paired(rows, a, b) {
  const key = r => r.world + ':' + r.seed, base = new Map(rows.filter(r => r.action === b).map(r => [key(r), r.score]));
  const d = rows.filter(r => r.action === a).map(r => r.score - base.get(key(r)));
  if (!d.length || d.some(x => !Number.isFinite(x))) throw Error('unpaired cells');
  const m = mean(d), sd = d.length > 1 ? Math.sqrt(d.reduce((n, x) => n + (x - m) ** 2, 0) / (d.length - 1)) : 0;
  return { n: d.length, mean: m, sd, z: sd > 0 ? m / (sd / Math.sqrt(d.length)) : m === 0 ? 0 : Math.sign(m) * Infinity };
}
/** Screen verdict of one candidate root: all n baseline playouts ok and the baseline win rate (draw = 1/2) in [lo, hi]. */
export function screenVerdict(rows, n, lo, hi) {
  const complete = rows.length === n && rows.every(r => r.status === 'ok');
  const winRate = complete ? mean(rows.map(r => (r.score + 1) / 2)) : null;
  return { complete, winRate, contested: complete && winRate >= lo - 1e-12 && winRate <= hi + 1e-12 };
}
/** Posterior-expectation labels and the draw-A/draw-B repeatability filter; rule.minZ adds the paired-z requirement. */
export function summarize(state, K, S, rule = {}) {
  const half = K / 2, cell = (a, w) => state.rows.filter(r => r.action === a && r.world === w);
  const complete = state.actions.every(a => Array.from({ length: K }, (_, w) => cell(a, w)).every(r => r.length === S && r.every(x => x.status === 'ok')));
  if (!complete) return { complete: false, cls: 'incomplete', repeatable: false };
  const m = (a, ws) => mean(state.rows.filter(r => r.action === a && ws.includes(r.world)).map(r => r.score));
  const all = [...Array(K).keys()], A = all.slice(0, half), B = all.slice(half);
  const actions = state.actions.map(a => ({ action: a, mean: m(a, all), meanA: m(a, A), meanB: m(a, B) }));
  const pick = k => best(actions.map(x => ({ a: x.action, v: x[k] })));
  const preferred = pick('mean'), bestA = pick('meanA'), bestB = pick('meanB');
  const base = actions.find(x => x.action === state.baseline), pref = actions.find(x => x.action === preferred);
  const advantage = pref ? pref.mean - base.mean : 0, advA = pref ? pref.meanA - base.meanA : 0, advB = pref ? pref.meanB - base.meanB : 0;
  let repeatable = Boolean(preferred && bestA === preferred && bestB === preferred && (preferred === state.baseline || (advA > 0 && advB > 0)));
  const strict = rule.minZ !== undefined;
  if (strict) {
    for (const x of actions) if (x.action !== state.baseline) x.paired = paired(state.rows, x.action, state.baseline);
    const others = actions.filter(x => x.action !== state.baseline);
    repeatable = repeatable && (preferred === state.baseline ? others.every(x => x.paired.z <= -rule.minZ) : pref.paired.z >= rule.minZ);
  }
  const baselineWinRate = (base.mean + 1) / 2;
  const cls = !repeatable ? 'unstable' : preferred === state.baseline ? 'confirm_e34' : 'change';
  const stay = !state.baseline.startsWith('switch '), toSwitch = Boolean(preferred?.startsWith('switch '));
  return { complete, actions, preferred, bestA, bestB, advantage, advA, advB, repeatable, cls, strict, baselineWinRate,
    switchContrast: state.actions.some(a => a.startsWith('switch ')) && stay,
    switchReluctance: cls === 'change' && stay && toSwitch,
    switchReluctanceUnfiltered: preferred !== null && preferred !== state.baseline && stay && toSwitch };
}

/** Wait until the registered probe says go. The 60 s yield wait checks the stop marker and the lane's stop signal every
 * second, so a stopped lane still writes its summary. */
export async function probe(c, limit = () => {}, waitMs = 60000) {
  const { execFileSync } = await import('node:child_process');
  const check = () => { limit(); if (fs.existsSync(c.stopMarker)) throw new LaneAbort('stop_marker'); };
  for (;;) {
    check();
    const r = JSON.parse(execFileSync(c.probe[0], c.probe.slice(1), { encoding: 'utf8' }).trim().split('\n').at(-1));
    check();
    if (!r.yield) return r;
    append(path.join(c.laneOut, 'yield.jsonl'), { t: new Date().toISOString(), reasons: r.reasons });
    for (let waited = 0; waited < waitMs; waited += 1000) { await new Promise(res => setTimeout(res, Math.min(1000, waitMs - waited))); check(); }
  }
}

/** e34's root distribution (with actor features) for the acting side; the worker state is restored afterwards. */
async function rootProposal(root, side, workers) {
  const p = await workers[side].rpc('propose', { features: true }); await workers[side].rpc('restore');
  assert.deepEqual(Object.keys(p.probabilities).sort(), [...legalChoices(root.requests[side])].sort(), 'native/e34 legal sets differ');
  return p;
}

/** `n` information-respecting opponent worlds for the acting side, seeded by `tag`; throws on unsupported histories. */
function drawWorlds(root, side, session, c, meta, tag, n) {
  const opp = other(side), nativeBattle = restoreBattle(root.text), oppSide = nativeBattle.sides[opp === 'p1' ? 0 : 1];
  try {
    const facts = publicFacts(publicHistory(session.traces[side]), opp), worlds = [];
    for (let w = 0; w < n; w++) {
      const prng = new PRNG(seedWords(`${tag}:${c.seed}:${meta.id}:${w}`));
      const world = sampleWorld(oppSide, facts, c.prior, () => prng.random());
      worlds.push({ world: w, sha256: sha(JSON.stringify(world)), sets: world });
    }
    return { facts, worlds };
  } finally { nativeBattle.destroy(); }
}

/** Contested-root screen: baseline (e34 argmax) playouts to game end in independently drawn worlds, one seed each. */
async function screenRoot(root, side, meta, session, workers, c, limit, p) {
  const t0 = performance.now(), { baseline } = comparedActions(p.probabilities, c.actions), n = c.screen.continuations;
  const row = { state: meta.id, game: meta.game, turn: root.turn, side, families: meta.families, baseline, rows: [], worldError: null };
  let drawn = null;
  try { drawn = drawWorlds(root, side, session, c, meta, 'screenworld', n); } catch (e) { row.worldError = String(e.message); }
  if (drawn) for (let w = 0; w < n; w++) {
    const r = await continuation(root, side, baseline, drawn.worlds[w].sets, drawn.facts, `screen:${c.seed}:${meta.id}:${w}`, workers, c, limit);
    const { choices, ...x } = r; row.rows.push({ world: w, worldSha256: drawn.worlds[w].sha256, ...x });
  }
  for (const s of SIDES) await workers[s].rpc('restore');
  Object.assign(row, screenVerdict(row.rows, n, c.screen.winLow, c.screen.winHigh), { seconds: (performance.now() - t0) / 1000 });
  append(path.join(c.laneOut, 'screen.jsonl'), row);
  return row;
}

async function labelRoot(root, side, meta, session, workers, c, limit, checks, p, screen = null) {
  const t0 = performance.now(), opp = other(side), out = c.laneOut;
  const { baseline, actions } = comparedActions(p.probabilities, c.actions);
  const nativeBattle = restoreBattle(root.text), oppSide = nativeBattle.sides[opp === 'p1' ? 0 : 1];
  const state = { id: meta.id, game: meta.game, turn: root.turn, side, families: meta.families, checkpointSha256: sha(root.text),
    probabilities: p.probabilities, indices: p.indices, baseline, actions, features: f32(p.features), logits: p.logits, facts: null, worlds: [], rows: [], checks: {},
    screen: screen && { winRate: screen.winRate, n: screen.rows.length } };
  let facts = null;
  try {
    facts = state.facts = publicFacts(publicHistory(session.traces[side]), opp);
    for (let w = 0; w < c.worlds; w++) {
      const prng = new PRNG(seedWords(`world:${c.seed}:${meta.id}:${w}`));
      const world = sampleWorld(oppSide, facts, c.prior, () => prng.random());
      state.worlds.push({ world: w, sha256: sha(JSON.stringify(world)), sets: world });
    }
  } catch (e) { state.worldError = String(e.message); }
  finally { nativeBattle.destroy(); }
  if (!state.worldError) {
    for (const a of actions) for (let w = 0; w < c.worlds; w++) for (let s = 0; s < c.seeds; s++) {
      if (c.screen && w === 0 && s === 0) await probe(c, limit);  // v2: yield check before every action pass
      const r = await continuation(root, side, a, state.worlds[w].sets, facts, `${c.seed}:${meta.id}:${w}:${s}`, workers, c, limit);
      const { choices, ...row } = r; state.rows.push({ action: a, world: w, seed: s, ...row });
      append(path.join(out, 'rows.jsonl'), { state: meta.id, action: a, world: w, seed: s, ...row });
    }
  }
  // Same-seed repeat of one real continuation (worker + native determinism).
  if (!state.worldError) {
    const again = await continuation(root, side, actions[0], state.worlds[0].sets, facts, `${c.seed}:${meta.id}:0:0`, workers, c, limit);
    const first = state.rows.find(r => r.action === actions[0] && r.world === 0 && r.seed === 0);
    state.checks.sameSeedRepeat = again.status === first.status && again.choicesSha256 === first.choicesSha256 && again.score === first.score;
  }
  if (checks.identity) {
    const label = `${c.seed}:${meta.id}:identity`, plain = await continuation(root, side, baseline, null, facts, label, workers, c, limit);
    const truthBattle = restoreBattle(root.text), truth = truthWorld(truthBattle.sides[opp === 'p1' ? 0 : 1]); truthBattle.destroy();
    const surgered = await continuation(root, side, baseline, truth, {}, label, workers, c, limit, true);
    state.checks.identitySurgery = { plain: plain.status, surgered: surgered.status, match: plain.status === 'ok' && plain.choicesSha256 === surgered.choicesSha256 && plain.score === surgered.score };
  }
  // Unmodified continuation: native hidden state and RNG untouched; must equal the source game's own future.
  const repro = await continuation(root, side, null, null, facts, null, workers, c, limit);
  state.checks.reproduction = { status: repro.status, choicesSha256: repro.choicesSha256 ?? null, score: repro.score ?? null, choices: repro.choices };
  for (const s of SIDES) await workers[s].rpc('restore');
  Object.assign(state, { summary: summarize(state, c.worlds, c.seeds, c.label ?? {}), seconds: (performance.now() - t0) / 1000 });
  return state;
}

/** What an interrupted lane already did, read back from its files (resume after a reboot). Every JSONL file must end in a
 * newline: partial trailing lines are moved aside and interrupted games closed (censored) by the run's closure tool first.
 * Games in source-games.jsonl (finished, failed or closed as interrupted) are never replayed; the quotas continue from the
 * states those games wrote and from every screen already spent. */
export function resumeState(laneOut) {
  const lines = name => {
    const p = path.join(laneOut, name); if (!fs.existsSync(p)) return [];
    const text = fs.readFileSync(p, 'utf8'); if (text && !text.endsWith('\n')) throw Error(`unrepaired partial line in ${name}`);
    return text.split('\n').filter(Boolean).map(l => JSON.parse(l));
  };
  for (const f of fs.readdirSync(laneOut)) if (f.endsWith('.jsonl')) lines(f);
  const games = lines('source-games.jsonl'), summaryPath = path.join(laneOut, 'lane-summary.json');
  return { done: new Set(games.map(g => g.game)), states: games.reduce((n, g) => n + g.roots.length, 0), candidates: lines('screen.jsonl').length,
    attempt: fs.readdirSync(laneOut).filter(f => /^runtime(\.\d+)?\.json$/.test(f)).length + 1,
    finished: fs.existsSync(summaryPath) ? JSON.parse(fs.readFileSync(summaryPath, 'utf8')) : null };
}

async function main(configPath, lane, mode) {
  const configText = fs.readFileSync(configPath, 'utf8'), c = JSON.parse(configText), reg = JSON.parse(fs.readFileSync(c.registration, 'utf8'));
  assert.equal(sha(configText), reg.configSha256, 'config not registered');
  lane = Number(lane); assert.ok(Number.isInteger(lane) && lane >= 0 && lane < c.lanes);
  const raw = fs.readFileSync(c.prior.file); assert.equal(sha(raw), c.prior.sha256); c.prior = JSON.parse(raw);
  c.laneOut = path.join(c.output, 'lane-' + lane);
  assert.ok(mode === undefined || mode === '--resume', 'unknown mode');
  const resumed = mode === '--resume' && fs.existsSync(c.laneOut) ? resumeState(c.laneOut) : null;
  if (!resumed) fs.mkdirSync(c.laneOut, { recursive: false });
  if (resumed?.finished) { console.log(JSON.stringify({ lane, alreadyFinished: true, fatal: resumed.finished.fatal })); process.exitCode = resumed.finished.fatal ? 1 : 0; return; }
  const suffix = resumed ? '.' + resumed.attempt : '';
  let stopping = null; const stop = signal => { stopping = signal; }; process.on('SIGTERM', () => stop('SIGTERM')); process.on('SIGINT', () => stop('SIGINT'));
  const limit = () => { if (stopping) throw new LaneAbort(stopping); };
  // One CPU process serves both seats over one copy of the weights; every RPC names its seat.
  const shared = new Worker(c.worker, 'both', c.laneOut, `both-worker${suffix}.log`);
  const workers = Object.fromEntries(SIDES.map(s => [s, { rpc: (op, data = {}) => shared.rpc(op, { ...data, side: s }) }]));
  const summary = { lane, started: new Date().toISOString(), states: 0, games: [], fatal: null,
    resumedFrom: resumed && { attempt: resumed.attempt, states: resumed.states, candidates: resumed.candidates, doneGames: [...resumed.done] } };
  let fatal = null, states = resumed?.states ?? 0, candidates = resumed?.candidates ?? 0, current = null;
  const budget = c.candidatesPerLane ?? Infinity, open = () => states < c.statesPerLane && candidates < budget;
  try {
    const hellos = []; for (const s of SIDES) hellos.push(await workers[s].rpc('hello')); write(path.join(c.laneOut, `runtime${suffix}.json`), hellos);
    for (const g of c.games.filter(g => g.game % c.lanes === lane)) {
      if (!open()) break;
      if (resumed?.done.has(g.game)) continue;
      await probe(c, limit); limit();
      const queue = [], battle = new Battle({ formatid: 'gen9uu', seed: seedWords(`source:${c.seed}:${g.game}`), send: (type, data) => queue.push({ type, data }) });
      const teams = [g.p1, g.p2];
      for (const t of teams) { assert.equal(sha(fs.readFileSync(t.file)), t.sha256); assert.equal(new TeamValidator('gen9uu').validateTeam(Teams.import(fs.readFileSync(t.file, 'utf8'))), null); }
      for (const s of SIDES) await workers[s].rpc('new_game', { game: g.game, seed: seedInt(`seat:${c.seed}:${g.game}`) });
      const session = new Session(battle, workers); session.queue = queue;
      const roots = [], gameRow = { game: g.game, families: [g.p1.family, g.p2.family], roots: [], skipped: [], error: null };
      let decision = 0, k = 0;
      try {
        for (const s of SIDES) { await workers[s].rpc('observe', { data: '|init|battle' }); session.traces[s].push('|init|battle'); battle.setPlayer(s, { name: 'Offline ' + s, team: Teams.import(fs.readFileSync(teams[s === 'p1' ? 0 : 1].file, 'utf8')) }); }
        battle.sendUpdates(); await session.flush();
        while (!battle.ended) {
          limit(); if (battle.turn > c.sourceTurnCap) throw Error('source turn cap');
          const ready = session.ready(); if (!ready.length) throw Error('Source has no action request');
          const side = (g.game + k) % 2 ? 'p2' : 'p1';
          if (k < c.rootTurns.length && battle.turn >= c.rootTurns[k] && open() && ready.length === 2
              && SIDES.every(s => session.requests[s].active && !session.requests[s].forceSwitch?.some(Boolean) && !session.requests[s].teamPreview)) {
            if (k + 1 < c.rootTurns.length && battle.turn >= c.rootTurns[k + 1]) { gameRow.skipped.push({ k, turn: battle.turn, reason: 'no eligible decision before next root turn' }); k++; continue; }
            if (legalChoices(session.requests[side]).length < 2) { gameRow.skipped.push({ k, turn: battle.turn, reason: 'single legal action' }); k++; continue; }
            assert.equal(queue.length, 0);
            const root = { text: JSON.stringify(battle.toJSON()), requests: structuredClone(session.requests), rqids: structuredClone(session.rqids), turn: battle.turn, choiceIndex: session.choices.length };
            for (const s of SIDES) await workers[s].rpc('save');
            const meta = { id: `g${g.game}-t${battle.turn}-${side}`, game: g.game, families: gameRow.families };
            current = meta.id; await probe(c, limit);
            const p = await rootProposal(root, side, workers);
            let screen = null;
            if (c.screen) {
              screen = await screenRoot(root, side, meta, session, workers, c, limit, p); candidates++;
              console.log(JSON.stringify({ lane, screened: meta.id, candidates, winRate: screen.winRate, contested: screen.contested, seconds: screen.seconds }));
              if (screen.contested) await probe(c, limit);
            }
            if (!screen || screen.contested) {
              const state = await labelRoot(root, side, meta, session, workers, c, limit, { identity: states < c.identityChecksPerLane }, p, screen);
              roots.push({ state, choiceIndex: root.choiceIndex }); states++;
              console.log(JSON.stringify({ lane, state: state.id, cls: state.summary.cls, baseline: state.baseline, preferred: state.summary.preferred, seconds: state.seconds }));
            }
            assert.equal(JSON.stringify(battle.toJSON()), root.text, 'source checkpoint mutated');
            current = null; k++;
          }
          const proposals = {};
          for (const s of ready) {
            proposals[s] = await workers[s].rpc('propose', { features: true });
            if (proposals[s].features) append(path.join(c.laneOut, 'features.jsonl'), { game: g.game, decision: decision++, turn: battle.turn, side: s, features: f32(proposals[s].features), logits: proposals[s].logits, choice: proposals[s].choice });
          }
          for (const s of ready) await session.choose(s, proposals[s].choice);
        }
      } catch (e) { gameRow.error = String(e.message); if (stopping || e instanceof WorkerError || e instanceof LaneAbort) throw e; }
      finally {
        // Reproduction check: each root's unmodified continuation must equal the source game's actual future.
        const future = session.choices.map(x => [x.side, x.turn, x.choice]);
        for (const { state, choiceIndex } of roots) {
          const r = state.checks.reproduction, actual = future.slice(choiceIndex);
          r.match = !gameRow.error && r.status === 'ok' && JSON.stringify(r.choices) === JSON.stringify(actual) && r.score === material(battle, state.side).score;
          delete r.choices;
          write(path.join(c.laneOut, state.id + '.json'), state); gameRow.roots.push(state.id);
        }
        Object.assign(gameRow, { completed: battle.ended, endTurn: battle.turn, winner: battle.winner ?? null });
        append(path.join(c.laneOut, 'source-games.jsonl'), gameRow); summary.games.push(gameRow); battle.destroy();
      }
    }
  } catch (e) { fatal = String(e.message); console.error(e.stack); }
  finally { await shared.close(); }
  Object.assign(summary, { states, candidates, fatal, inProgress: current, finished: new Date().toISOString(), workerExit: shared.exit });
  write(path.join(c.laneOut, 'lane-summary.json'), summary); console.log(JSON.stringify({ lane, states, fatal }));
  if (fatal) process.exitCode = 1;
}
if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) await main(process.argv[2], process.argv[3], process.argv[4]);
