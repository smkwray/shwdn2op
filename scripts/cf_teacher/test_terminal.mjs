import test from 'node:test';
import assert from 'node:assert/strict';
import Showdown from 'pokemon-showdown';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { legalChoices, routeMessage, restoreBattle, Worker, WorkerError } from './pilot.mjs';
import { publicHistory } from './belief.mjs';
import { applyWorld, comparedActions, continuation, evidenceExclusions, LaneAbort, paired, priorEntry, probe, publicFacts, resumeState, sampleWorld, screenVerdict, seedWords, summarize, truthWorld } from './terminal.mjs';
const revealedFacts = publicFacts;
const { Battle, PRNG } = Showdown;

const mon = (species, moves, item, ability, teraType, nature = 'Jolly') =>
  ({ species, moves, item, ability, teraType, nature, evs: { hp: 4, atk: 252, def: 0, spa: 0, spd: 0, spe: 252 }, level: 100 });
const TEAM1 = [mon('Garchomp', ['earthquake', 'dragonclaw', 'swordsdance', 'stealthrock'], 'Leftovers', 'Rough Skin', 'Steel'),
  mon('Rotom-Wash', ['hydropump', 'voltswitch', 'willowisp', 'painsplit'], 'Leftovers', 'Levitate', 'Water', 'Bold'),
  mon('Scizor', ['bulletpunch', 'uturn', 'swordsdance', 'knockoff'], 'Choice Band', 'Technician', 'Steel', 'Adamant')];
const TEAM2 = [mon('Tyranitar', ['stoneedge', 'crunch', 'earthquake', 'stealthrock'], 'Choice Band', 'Sand Stream', 'Rock', 'Adamant'),
  mon('Skarmory', ['bravebird', 'roost', 'spikes', 'whirlwind'], 'Rocky Helmet', 'Sturdy', 'Dragon', 'Impish'),
  mon('Slowbro', ['scald', 'slackoff', 'futuresight', 'thunderwave'], 'Heavy-Duty Boots', 'Regenerator', 'Fairy', 'Bold')];
const entry = (moves, items, abilities, teras) => ({ Moves: Object.fromEntries(moves.map((m, i) => [m, 10 - i])),
  Items: Object.fromEntries(items.map((m, i) => [m, 5 - i])), Abilities: Object.fromEntries(abilities.map(a => [a, 1])),
  Spreads: { 'Adamant:252/252/0/0/4/0': 2, 'Careful:252/4/0/0/252/0': 1 }, 'Tera Types': Object.fromEntries(teras.map(t => [t, 1])) });
const PRIOR = { data: {
  Tyranitar: entry(['stoneedge', 'crunch', 'earthquake', 'stealthrock', 'icebeam', 'firepunch'], ['choiceband', 'leftovers', 'airballoon'], ['sandstream', 'unnerve'], ['ghost', 'flying']),
  Skarmory: entry(['bravebird', 'roost', 'spikes', 'whirlwind', 'bodypress', 'irondefense'], ['rockyhelmet', 'leftovers'], ['sturdy', 'keeneye'], ['dragon', 'water']),
  Slowbro: entry(['scald', 'slackoff', 'futuresight', 'thunderwave', 'psyshock', 'calmmind'], ['heavydutyboots', 'leftovers'], ['regenerator', 'owntempo'], ['fairy', 'water']) } };

function play(turns, seed = 'test') {
  const traces = { p1: [], p2: [] }, battle = new Battle({ formatid: 'gen9uu', seed: seedWords(seed), send: (type, data) => {
    const r = routeMessage({ type, data }); for (const s of ['p1', 'p2']) if (r[s]) traces[s].push(r[s]); } });
  battle.setPlayer('p1', { name: 'A', team: structuredClone(TEAM1) }); battle.setPlayer('p2', { name: 'B', team: structuredClone(TEAM2) }); battle.sendUpdates();
  const prng = new PRNG(seedWords(seed + ':choices'));
  step(battle, prng, () => battle.turn >= turns);
  return { battle, traces, prng };
}
function step(battle, prng, done) {
  for (let i = 0; i < 2000 && !battle.ended && !done(); i++) for (const side of battle.sides) {
    const r = side.activeRequest; if (!r || r.wait || side.isChoiceDone()) continue;
    if (r.teamPreview) { battle.choose(side.id, 'default'); continue; }
    const legal = legalChoices(r); battle.choose(side.id, legal[prng.random(legal.length)]);
  }
  battle.sendUpdates();
}

test('compared actions: argmax, best contrasting kind, then next most probable', () => {
  assert.deepEqual(comparedActions({ 'move 1': .5, 'move 2': .3, 'switch 3': .15, 'switch 4': .05 }),
    { baseline: 'move 1', actions: ['move 1', 'switch 3', 'move 2'] });
  assert.deepEqual(comparedActions({ 'switch 2': .6, 'switch 3': .3, 'move 1': .1 }).actions, ['switch 2', 'move 1', 'switch 3']);
  assert.deepEqual(comparedActions({ 'move 1': .9, 'move 2': .1 }).actions, ['move 1', 'move 2']);
});

test('summary: posterior mean labels, draw A/B repeatability and the switch-reluctance class', () => {
  const rows = (scores) => Object.entries(scores).flatMap(([action, perWorld]) => perWorld.flatMap((v, world) => [0, 1].map(seed => ({ action, world, seed, status: 'ok', score: v }))));
  const base = { baseline: 'move 1', actions: ['move 1', 'switch 3', 'move 2'] };
  const change = summarize({ ...base, rows: rows({ 'move 1': [-1, 0, -1, 0], 'switch 3': [1, 1, 0, 1], 'move 2': [-1, -1, -1, -1] }) }, 4, 2);
  assert.equal(change.cls, 'change'); assert.equal(change.preferred, 'switch 3'); assert.ok(change.switchReluctance);
  assert.equal(change.advantage, 1.25);
  // Best in the pooled mean but not in draw B: unstable, and never a label.
  const unstable = summarize({ ...base, rows: rows({ 'move 1': [-1, -1, 1, 1], 'switch 3': [1, 1, 0, 0], 'move 2': [-1, -1, -1, -1] }) }, 4, 2);
  assert.equal(unstable.cls, 'unstable'); assert.equal(unstable.switchReluctance, false); assert.ok(unstable.switchReluctanceUnfiltered);
  const confirm = summarize({ ...base, rows: rows({ 'move 1': [1, 1, 1, 1], 'switch 3': [0, 0, 0, 0], 'move 2': [-1, 1, -1, -1] }) }, 4, 2);
  assert.equal(confirm.cls, 'confirm_e34');
  const failed = rows({ 'move 1': [1, 1, 1, 1], 'switch 3': [0, 0, 0, 0], 'move 2': [0, 0, 0, 0] }); failed[3].status = 'censored';
  assert.equal(summarize({ ...base, rows: failed }, 4, 2).cls, 'incomplete');
});

test('v2 strict rule: a change needs paired z >= minZ, so a lucky 3-way best that passes the A/B filter is not a label', () => {
  // 8 worlds x 1 seed; draw A = worlds 0-3, draw B = 4-7.
  const rows = (scores) => Object.entries(scores).flatMap(([action, v]) => v.map((score, world) => ({ action, world, seed: 0, status: 'ok', score })));
  const base = { baseline: 'move 1', actions: ['move 1', 'switch 3', 'move 2'] };
  const weak = { ...base, rows: rows({ 'move 1': [-1, 1, -1, 1, -1, 1, -1, 1], 'switch 3': [1, 1, -1, 1, 1, 1, -1, 1], 'move 2': [-1, -1, -1, -1, -1, -1, -1, -1] }) };
  assert.equal(summarize(weak, 8, 1).cls, 'change', 'v1 rule accepts it');
  const strict = summarize(weak, 8, 1, { minZ: 2 });
  assert.equal(strict.cls, 'unstable'); assert.equal(strict.switchReluctance, false); assert.ok(strict.switchReluctanceUnfiltered);
  assert.ok(strict.actions.find(x => x.action === 'switch 3').paired.z < 2);
  const strong = { ...base, rows: rows({ 'move 1': [-1, -1, -1, 1, -1, -1, -1, 1], 'switch 3': [1, 1, 1, 1, 1, 1, 1, 1], 'move 2': [-1, -1, -1, -1, -1, -1, -1, 1] }) };
  const s2 = summarize(strong, 8, 1, { minZ: 2 });
  assert.equal(s2.cls, 'change'); assert.ok(s2.switchReluctance); assert.equal(s2.baselineWinRate, 0.25);
  // Confirm needs the baseline to beat every other compared action by z >= minZ.
  const conf = { ...base, rows: rows({ 'move 1': [1, 1, 1, 1, 1, 1, 1, 1], 'switch 3': [-1, -1, -1, -1, -1, -1, -1, 1], 'move 2': [-1, -1, -1, 1, -1, -1, -1, -1] }) };
  assert.equal(summarize(conf, 8, 1, { minZ: 2 }).cls, 'confirm_e34');
  const half = { ...base, rows: rows({ 'move 1': [1, 1, 1, 1, 1, 1, 1, 1], 'switch 3': [-1, -1, -1, -1, -1, -1, -1, 1], 'move 2': [1, 1, 1, 0, 1, 1, 1, 0] }) };
  assert.equal(summarize(half, 8, 1).cls, 'confirm_e34'); assert.equal(summarize(half, 8, 1, { minZ: 2 }).cls, 'unstable');
});

test('paired differences use common cells; unpaired cells fail loudly', () => {
  const r = [{ action: 'a', world: 0, seed: 0, score: 1 }, { action: 'a', world: 1, seed: 0, score: 1 }, { action: 'b', world: 0, seed: 0, score: -1 }, { action: 'b', world: 1, seed: 0, score: 1 }];
  assert.deepEqual(paired(r, 'a', 'b'), { n: 2, mean: 1, sd: Math.SQRT2, z: 1 });
  assert.equal(paired(r.map(x => ({ ...x, score: 0 })), 'a', 'b').z, 0);
  assert.throws(() => paired(r.slice(0, 3), 'a', 'b'), /unpaired/);
});

test('screen verdict: contested only when every playout is ok and the win rate lies in [lo, hi]', () => {
  const rows = (w, l, d = 0) => [...Array(w).fill(1), ...Array(l).fill(-1), ...Array(d).fill(0)].map(score => ({ status: 'ok', score }));
  assert.deepEqual(screenVerdict(rows(5, 11), 16, .3, .7), { complete: true, winRate: .3125, contested: true });
  assert.equal(screenVerdict(rows(4, 12), 16, .3, .7).contested, false);
  assert.equal(screenVerdict(rows(12, 4), 16, .3, .7).contested, false);
  assert.equal(screenVerdict(rows(4, 11, 1), 16, .3, .7).winRate, .28125);
  const failed = rows(8, 8); failed[0] = { status: 'censored' };
  assert.deepEqual(screenVerdict(failed, 16, .3, .7), { complete: false, winRate: null, contested: false });
  assert.equal(screenVerdict(rows(8, 7), 16, .3, .7).complete, false, 'a missing playout is incomplete');
});

test('surgery keeps every public fact, replaces hidden ones, and the battle plays on to the end', () => {
  const { battle, traces } = play(4);
  assert.ok(!battle.ended && battle.turn >= 4);
  const text = JSON.stringify(battle.toJSON()), facts = revealedFacts(publicHistory(traces.p1), 'p2');
  const before = Object.fromEntries(battle.sides[1].pokemon.map(P => [P.baseSpecies.name, { shared: P.getHealth().shared, slots: P.baseMoveSlots.map(m => ({ ...m })) }]));
  for (let w = 0; w < 6; w++) {
    const b = restoreBattle(text), prng = new PRNG(seedWords('w' + w)), world = sampleWorld(b.sides[1], facts, PRIOR, () => prng.random());
    applyWorld(b, 'p2', world, facts);
    for (const P of b.sides[1].pokemon) {
      const name = P.baseSpecies.name, f = facts[name.toLowerCase()] ?? { moves: [] }, was = before[name];
      assert.equal(P.getHealth().shared, was.shared, 'public HP unchanged');
      for (const m of f.moves) assert.deepEqual(P.baseMoveSlots.find(x => x.id === m), was.slots.find(x => x.id === m), 'revealed move and PP kept');
      assert.equal(P.moveSlots.length, 4);
      if (f.item !== undefined) assert.equal(P.item, battle.sides[1].pokemon.find(x => x.baseSpecies.name === name).item);
      const ex = evidenceExclusions(battle.sides[1].pokemon.find(x => x.baseSpecies.name === name), f);
      if (f.item === undefined) assert.ok(!ex.items.has(P.item), 'evidence exclusion respected');
      if (f.ability === undefined) assert.ok(!ex.abilities.has(P.ability));
    }
    const req = b.getRequests(b.requestState)[1];
    assert.deepEqual(req.side.pokemon.map(p => p.moves.length), b.sides[1].pokemon.map(() => 4));
    step(b, new PRNG(seedWords('cont' + w)), () => false);
    assert.ok(b.ended, 'continuation reaches the end'); b.destroy();
  }
});

test('identity surgery is a no-op on the serialized battle when exact HP is kept', () => {
  const { battle } = play(5, 'identity');
  const text = JSON.stringify(battle.toJSON()), b = restoreBattle(text);
  applyWorld(b, 'p2', truthWorld(b.sides[1]), {}, true);
  const plain = restoreBattle(text);  // fromJSON itself normalizes a few fields; compare like with like
  assert.ok(JSON.stringify(b.toJSON()) === JSON.stringify(plain.toJSON()), 'identity surgery changed the battle');
});

test('the unobserved Tyranitar ability/airballoon rule follows what the acting player saw', () => {
  const { battle, traces } = play(2, 'evidence');
  const facts = revealedFacts(publicHistory(traces.p1), 'p2'), ttar = battle.sides[1].pokemon.find(p => p.baseSpecies.name === 'Tyranitar');
  const ex = evidenceExclusions(ttar, facts.tyranitar ?? { moves: [] });
  if (facts.tyranitar?.ability) assert.equal(ex.abilities.size, 0);
  else if (ttar.previouslySwitchedIn > 0 || ttar.isActive) assert.ok(ex.abilities.has('sandstream'));
});

test('public facts: Trick and called moves are handled, set-copying moves fail explicitly', () => {
  const h = ['|switch|p2a: Rotom|Rotom-Wash|100/100', '|move|p2a: Rotom|Trick|p1a: Garchomp', '|-item|p2a: Rotom|Leftovers|[from] move: Trick',
    '|-item|p1a: Garchomp|Choice Scarf|[from] move: Trick', '|move|p2a: Rotom|Sleep Talk|p2a: Rotom', '|move|p2a: Rotom|Hydro Pump|p1a: Garchomp|[from]move: Sleep Talk',
    '|detailschange|p2a: Rotom|Rotom-Wash', '|-damage|p2a: Rotom|80/100|[from] item: Life Orb'].join('\n');
  const f = publicFacts(h, 'p2').rotomwash;
  assert.deepEqual(f.moves, ['trick', 'sleeptalk']);
  assert.equal(f.item, 'Life Orb');
  assert.throws(() => publicFacts('|switch|p2a: Mew|Mew|100/100\n|move|p2a: Mew|Transform|p1a: X', 'p2'), /unsupported history move: transform/);
  assert.throws(() => publicFacts('|switch|p2a: Zoroark|Zoroark-Hisui|100/100\n|replace|p2a: Zoroark|Zoroark-Hisui', 'p2'), /unsupported history/);
});

test('Trace credits the copied ability to its owner; -activate reveals abilities; formes fall back to the base prior entry', () => {
  const h = ['|switch|p2a: Gardevoir|Gardevoir, F|100/100', '|switch|p1a: Fezandipiti|Fezandipiti, M|100/100',
    '|-ability|p2a: Gardevoir|Toxic Chain|[from] ability: Trace|[of] p1a: Fezandipiti',
    '|switch|p2a: Iron Moth|Iron Moth|100/100', '|-activate|p2a: Iron Moth|ability: Quark Drive'].join('\n');
  assert.equal(publicFacts(h, 'p2').gardevoir.ability, 'Trace');
  assert.equal(publicFacts(h, 'p1').fezandipiti.ability, 'Toxic Chain');
  assert.equal(publicFacts(h, 'p2').ironmoth.ability, 'Quark Drive');
  const prior = { data: { Keldeo: { Moves: {} } } };
  assert.equal(priorEntry(prior, Showdown.Dex.species.get('Keldeo-Resolute')), prior.data.Keldeo);
  assert.throws(() => priorEntry(prior, Showdown.Dex.species.get('Garchomp')), /missing prior species/);
});

// Lane faults: a dead worker or a stop must end the lane, never be recorded as failed continuations (uu_counterfactual_teacher_v2
// recorded the guard's own teardown as ~1 ms "failed" label continuations before an unguarded RPC killed the lane).
const scratch = () => fs.mkdtempSync(path.join(os.tmpdir(), 'cf-terminal-'));
const rootOf = battle => ({ text: JSON.stringify(battle.toJSON()), requests: {}, rqids: { p1: 0, p2: 0 }, turn: battle.turn });

test('a dead worker propagates out of continuation as a WorkerError; a worker-reported error is a failed continuation', async () => {
  const { battle } = play(3, 'dead-worker'), root = rootOf(battle), c = { turnCap: 150, dispatchCap: 600 };
  const dead = new Worker({ command: process.execPath, args: ['-e', 'process.exit(3)', '--'], env: {} }, 'both', scratch());
  await dead.done;
  const workers = { p1: dead, p2: dead };
  await assert.rejects(continuation(root, 'p1', null, null, {}, 'x', workers, c, () => {}), e => e instanceof WorkerError && /exited 3/.test(e.message));
  const live = new Worker({ command: process.execPath, args: ['-e', "process.stdin.once('data', () => process.exit(0))", '--'], env: {} }, 'both', scratch());
  await assert.rejects(continuation(root, 'p1', null, null, {}, 'x', { p1: live, p2: live }, c, () => {}), WorkerError, 'exit during a pending RPC');
  const reported = { rpc: async () => { throw Error('decoder failed'); } };
  const row = await continuation(root, 'p1', null, null, {}, 'x', { p1: reported, p2: reported }, c, () => {});
  assert.equal(row.status, 'failed'); assert.equal(row.reason, 'decoder failed');
});

test('the requested root action is committed for the intervention seat on either side; the other seat keeps its proposal', async () => {
  // Why: a counterfactual row is labelled with its requested action; if the intervention seat played its own proposal
  // instead, every alternative for that seat would be the same continuation under a different label.
  const { battle } = play(3, 'root-intervention');
  const requests = { p1: battle.sides[0].activeRequest, p2: battle.sides[1].activeRequest };
  assert.ok(requests.p1 && requests.p2 && !requests.p1.wait && !requests.p2.wait, 'both seats actionable at the root');
  const root = { ...rootOf(battle), requests: structuredClone(requests) };
  const stub = side => {
    let request = structuredClone(requests[side]);
    return { rpc: async (method, args = {}) => {
      if (method === 'observe') for (const line of args.data.split('\n')) if (line.startsWith('|request|')) request = JSON.parse(line.slice(9));
      if (method !== 'propose') return {};
      const legal = legalChoices(request);
      return { choice: legal[0], probabilities: Object.fromEntries(legal.map(c => [c, 1 / legal.length])) };
    } };
  };
  for (const side of ['p1', 'p2']) {
    const legal = legalChoices(requests[side]); assert.ok(legal.length > 1);
    const wanted = legal[legal.length - 1], otherSide = side === 'p1' ? 'p2' : 'p1';
    const row = await continuation(root, side, wanted, null, {}, 'x', { p1: stub('p1'), p2: stub('p2') }, { turnCap: 0, dispatchCap: 2 }, () => {});
    const committed = Object.fromEntries(row.choices.slice(0, 2).map(([s, , c]) => [s, c]));
    assert.equal(committed[side], wanted, `${side} root intervention committed`);
    assert.equal(committed[otherSide], legalChoices(requests[otherSide])[0], `${otherSide} keeps its proposal`);
  }
});

test('a lane stop propagates out of continuation instead of becoming a failed continuation', async () => {
  const { battle } = play(3, 'lane-stop'), root = rootOf(battle), ok = { rpc: async () => ({}) };
  await assert.rejects(continuation(root, 'p1', null, null, {}, 'x', { p1: ok, p2: ok }, { turnCap: 150, dispatchCap: 600 },
    () => { throw new LaneAbort('SIGTERM'); }), LaneAbort);
});

test('the yield wait ends within about a second of a stop marker or a stop signal', async () => {
  const dir = scratch(), c = { probe: [process.execPath, '-e', 'console.log(JSON.stringify({yield:true,reasons:["busy"]}))'],
    laneOut: dir, stopMarker: path.join(dir, 'STOP') };
  setTimeout(() => fs.writeFileSync(c.stopMarker, ''), 300);
  let t0 = Date.now();
  await assert.rejects(probe(c, () => {}), e => e instanceof LaneAbort && e.message === 'stop_marker');
  assert.ok(Date.now() - t0 < 5000, 'stop marker honoured inside the 60 s wait');
  fs.rmSync(c.stopMarker);
  let stopping = null; setTimeout(() => { stopping = 'SIGTERM'; }, 300); t0 = Date.now();
  await assert.rejects(probe(c, () => { if (stopping) throw new LaneAbort(stopping); }), LaneAbort);
  assert.ok(Date.now() - t0 < 5000, 'stop signal honoured inside the 60 s wait');
  assert.equal(fs.readFileSync(path.join(dir, 'yield.jsonl'), 'utf8').trim().split('\n').length, 2);
  const go = { ...c, probe: [process.execPath, '-e', 'console.log(JSON.stringify({yield:false,reasons:[]}))'] };
  assert.deepEqual(await probe(go), { yield: false, reasons: [] });
});

// Reboot survival: a resumed lane continues from its files. Closed games (finished, failed or closed as interrupted) are never
// replayed, the quotas keep every state written and every screen spent, and an unrepaired partial line refuses to resume.
test('resumeState reads quotas and closed games back from the lane files', () => {
  const dir = scratch(), put = (f, rows) => fs.writeFileSync(path.join(dir, f), rows.map(r => JSON.stringify(r) + '\n').join(''));
  put('source-games.jsonl', [{ game: 0, roots: ['g0-t5-p1', 'g0-t8-p2'], skipped: [], error: null },
    { game: 4, roots: [], skipped: [], error: 'interrupted', interrupted: true, censoredRoots: ['g4-t5-p1'] }]);
  put('screen.jsonl', [{ state: 'g0-t5-p1' }, { state: 'g0-t8-p2' }, { state: 'g0-t11-p1' }, { state: 'g4-t5-p1' }]);
  put('rows.jsonl', [{ state: 'g4-t5-p1' }]);
  fs.writeFileSync(path.join(dir, 'runtime.json'), '[]\n');
  let r = resumeState(dir);
  assert.deepEqual([...r.done], [0, 4]); assert.equal(r.states, 2, 'censored roots do not count as states');
  assert.equal(r.candidates, 4, 'every screen already spent counts against the budget'); assert.equal(r.attempt, 2); assert.equal(r.finished, null);
  fs.writeFileSync(path.join(dir, 'runtime.2.json'), '[]\n'); assert.equal(resumeState(dir).attempt, 3);
  fs.appendFileSync(path.join(dir, 'rows.jsonl'), '{"state":"g8-t5');
  assert.throws(() => resumeState(dir), /unrepaired partial line in rows.jsonl/);
  fs.writeFileSync(path.join(dir, 'rows.jsonl'), '');
  fs.writeFileSync(path.join(dir, 'lane-summary.json'), JSON.stringify({ lane: 0, fatal: null }));
  assert.deepEqual(resumeState(dir).finished, { lane: 0, fatal: null }, 'a finished lane is not run again');
});
