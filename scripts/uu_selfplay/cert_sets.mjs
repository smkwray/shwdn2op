// Certification supply: public Gen 9 UU replay log -> per-seat revealed sets, one frozen coherent completion, in-process
// legality. Used by cert_supply.py (`sets` and `audit`); stdin/stdout JSONL, no network, no randomness.
//
//   node cert_sets.mjs PSDIR STATS.json < records.jsonl > sets.jsonl
//
// records.jsonl: {"id", "log"} per replay (sanitized log) or {"id", "log", "truth": {"p1": packed, "p2": packed}} for
// masked known-team fixtures. STATS.json: {"species": {Species: {abilities, items, moves, spreads, teras}}} usage
// weights (cert_supply.py `stats` merges the frozen Smogon chaos files). PSDIR: the pinned pokemon-showdown package.
//
// Per seat: canonical preview species (wildcard formes resolved only from the log), the family key (SHA-256 of the
// sorted canonical names joined by "|"), every revealed field, contradictions, and the completed set with a flag per
// imputed field. Completion is deterministic: revealed fields are kept; each hidden field takes the highest-usage value
// that keeps the set legal under TeamValidator(gen9uu), searched in a fixed order. Nicknames never reach the output.
import {createRequire} from 'node:module';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {createInterface} from 'node:readline';

const require = createRequire(import.meta.url);
const sha = s => createHash('sha256').update(s).digest('hex');
const SIDES = ['p1', 'p2'];
const MAX_ATTEMPTS = 400;

export function loadSim(psdir) {
	return require(psdir + '/dist/sim');
}

const tagOf = (parts, name) => {
	for (const p of parts) if (p.startsWith(`[${name}]`)) return p.slice(name.length + 2).trim();
	return null;
};
const refSide = ref => (/^(p[12])[a-c]?:/.exec(ref || '') || [])[1];
const refName = ref => (ref || '').replace(/^p[12][a-c]?:\s*/, '');
const refSlot = ref => (/^(p[12][a-c]):/.exec(ref || '') || [])[1];

function parseDetails(details) {
	const [species, ...rest] = details.split(',').map(s => s.trim());
	const out = {species, level: 100, gender: ''};
	for (const r of rest) {
		if (/^L\d+$/.test(r)) out.level = Number(r.slice(1));
		else if (r === 'M' || r === 'F') out.gender = r;
	}
	return out;
}

/** Revealed fields per seat from a spectator log. Returns {seats: {p1, p2}} with mons in preview order. */
export function extract(log, Dex) {
	const lines = log.split('\n');
	const seats = {p1: {mons: [], refs: new Map(), active: new Map(), issues: []}, p2: {mons: [], refs: new Map(), active: new Map(), issues: []}};
	for (const line of lines) {
		const p = line.split('|');
		if (p[1] === 'poke' && seats[p[2]]) {
			const d = parseDetails(p[3]);
			seats[p[2]].mons.push({preview: d.species, species: null, level: d.level, gender: d.gender, moves: [], item: null,
				itemChanged: false, ability: null, abilityChanged: false, tera: null, conflicts: []});
		}
	}
	const sameBase = (a, b) => Dex.species.get(a).baseSpecies === Dex.species.get(b).baseSpecies;
	const bind = (seat, ref, details) => {
		const s = seats[seat], d = parseDetails(details), name = refName(ref);
		let idx = s.refs.get(name);
		if (idx === undefined || !(s.mons[idx].species === d.species || sameBase(s.mons[idx].preview, d.species))) {
			idx = s.mons.findIndex(m => m.species === d.species);
			if (idx < 0) idx = s.mons.findIndex(m => !m.species && (m.preview === d.species ||
				(m.preview.endsWith('-*') && sameBase(m.preview.slice(0, -2), d.species)) || sameBase(m.preview, d.species)));
			if (idx < 0) { s.issues.push('switch_species_not_in_preview'); return null; }
			if (!s.mons[idx].species) s.mons[idx].species = d.species;
			s.refs.set(name, idx);
		}
		return idx;
	};
	const monOf = ref => {
		const seat = refSide(ref);
		if (!seat) return null;
		const s = seats[seat], idx = s.refs.get(refName(ref));
		if (idx === undefined) return null;
		const slot = refSlot(ref), act = slot && s.active.get(slot);
		if (act && act.idx === idx && act.transformed) return null; // a transformed mon reveals its copy, not itself
		return s.mons[idx];
	};
	const events = []; // [seq, seat, idx, kind, value] so an Illusion break can reassign earlier events
	const record = (ref, kind, value) => {
		const seat = refSide(ref);
		if (!seat) return;
		const s = seats[seat], idx = s.refs.get(refName(ref));
		if (idx === undefined) return;
		const slot = refSlot(ref), act = slot && s.active.get(slot);
		if (act && act.idx === idx && act.transformed && kind !== 'tera') return;
		const ev = [events.length, seat, idx, kind, value];
		events.push(ev);
		if (act && act.idx === idx) act.events.push(ev);
	};
	for (const line of lines) {
		const p = line.split('|');
		const kind = p[1];
		if (kind === 'switch' || kind === 'drag') {
			const seat = refSide(p[2]);
			if (!seats[seat]) continue;
			const idx = bind(seat, p[2], p[3]);
			if (idx !== null) seats[seat].active.set(refSlot(p[2]), {idx, transformed: false, events: []});
			continue;
		}
		if (kind === 'replace') { // Illusion broken: everything since the switch-in was the illusionist's
			const seat = refSide(p[2]), slot = refSlot(p[2]);
			if (!seats[seat]) continue;
			const prev = seats[seat].active.get(slot);
			const d = parseDetails(p[3]), s = seats[seat];
			let idx = s.mons.findIndex(m => m.species === d.species || (!m.species && sameBase(m.preview.replace(/-\*$/, ''), d.species)));
			if (idx < 0) { s.issues.push('replace_species_not_in_preview'); continue; }
			if (!s.mons[idx].species) s.mons[idx].species = d.species;
			s.refs.set(refName(p[2]), idx);
			if (prev) for (const ev of prev.events) ev[2] = idx;
			s.active.set(slot, {idx, transformed: false, events: prev ? prev.events : []});
			continue;
		}
		if (kind === 'detailschange') { const m = monOf(p[2]); if (m && !m.species) m.species = parseDetails(p[3]).species; continue; }
		if (kind === '-transform') {
			const seat = refSide(p[2]), slot = refSlot(p[2]);
			const a = seats[seat] && seats[seat].active.get(slot);
			const fromAbility = tagOf(p, 'from');
			if (fromAbility && fromAbility.startsWith('ability:')) record(p[2], 'ability', fromAbility.slice(8).trim());
			if (a) a.transformed = true;
			continue;
		}
		if (kind === 'move') {
			if (p.slice(4).some(x => x.startsWith('[from]') || x.startsWith('[zeffect]'))) continue;
			if (p[3] === 'Struggle' || p[3] === 'Recharge') continue;
			record(p[2], 'move', p[3]);
			continue;
		}
		if (kind === '-terastallize') { record(p[2], 'tera', p[3]); continue; }
		const from = tagOf(p, 'from'), of = tagOf(p, 'of');
		if (kind === '-item') {
			if (from && /^(move: (Trick|Switcheroo|Thief|Covet|Bestow)|ability: (Pickpocket|Magician))/.test(from)) {
				record(p[2], 'itemChanged', true);
				if (of) record(of, 'itemChanged', true);
				continue;
			}
			if (from && /^ability: Frisk/.test(from)) { record(p[2], 'item', p[3]); record(of, 'ability', 'Frisk'); continue; }
			if (from && /^(ability: (Harvest|Pickup)|move: Recycle)/.test(from)) continue;
			if (!from) record(p[2], 'item', p[3]);
			continue;
		}
		if (kind === '-enditem') {
			if (from === 'stealeat' || (from && from.startsWith('move: '))) { // Bug Bite / Knock Off / Incinerate
				record(p[2], 'item', p[3]); record(p[2], 'itemChanged', true); continue;
			}
			record(p[2], 'item', p[3]); record(p[2], 'itemChanged', true);
			continue;
		}
		if (kind === '-ability') {
			if (from && /^ability: Trace/.test(from)) { record(p[2], 'ability', 'Trace'); record(p[2], 'abilityChanged', true); if (of) record(of, 'ability', p[3]); continue; }
			if (from && from.startsWith('move:')) { record(p[2], 'abilityChanged', true); continue; }
			if (from && /^ability: (Mummy|Lingering Aroma|Wandering Spirit|Power of Alchemy|Receiver)/.test(from)) {
				record(p[2], 'abilityChanged', true); if (of) record(of, 'abilityChanged', true); continue;
			}
			record(p[2], 'ability', p[3]);
			continue;
		}
		if (kind === '-activate' && p[3] && /^move: (Skill Swap|Doodle|Role Play|Entrainment)/.test(p[3])) {
			record(p[2], 'abilityChanged', true); if (of) record(of, 'abilityChanged', true); continue;
		}
		if (kind === '-activate' || kind === '-block' || kind === 'cant') {
			const what = p[3] || '';
			if (what.startsWith('item: ')) record(p[2], 'item', what.slice(6));
			else if (what.startsWith('ability: ')) record(p[2], 'ability', what.slice(9));
		}
		// The effect's owner is the [of] Pokémon when named (Rocky Helmet, Drought, Cursed Body), else the line's subject;
		// a heal's [of] is the attacker (Water Absorb, Volt Absorb), so a heal belongs to its subject.
		const owner = kind === '-heal' ? p[2] : of || p[2];
		if (from && from.startsWith('item: ')) record(owner, 'item', from.slice(6));
		else if (from && from.startsWith('ability: ')) record(owner, 'ability', from.slice(9));
	}
	for (const [, seat, idx, kind, value] of events) {
		const m = seats[seat].mons[idx];
		if (kind === 'move') { if (!m.moves.includes(value)) m.moves.push(value); }
		else if (kind === 'tera') { if (m.tera && m.tera !== value) m.conflicts.push('tera'); m.tera = m.tera || value; }
		else if (kind === 'itemChanged') m.itemChanged = true;
		else if (kind === 'abilityChanged') m.abilityChanged = true;
		else if (kind === 'item') {
			if (m.itemChanged) continue;
			if (m.item && m.item !== value) m.conflicts.push('item'); else m.item = value;
		} else if (kind === 'ability') {
			if (m.abilityChanged) continue;
			if (m.ability && m.ability !== value) m.conflicts.push('ability'); else m.ability = value;
		}
	}
	return seats;
}

const ranked = (weights, allowed) => Object.entries(weights || {})
	.filter(([k, w]) => w > 0 && k && k !== 'nothing' && (!allowed || allowed(k)))
	.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1)).map(([k]) => k);

/** One deterministic legal completion of a revealed mon, or {reason}. */
export function complete(mon, stats, sim, validator) {
	const {Dex} = sim;
	const sp = Dex.species.get(mon.species);
	const fb = stats.fallback || {};
	const st = stats.species[sp.name] || stats.species[sp.baseSpecies] || fb[sp.name] || fb[sp.baseSpecies];
	if (!st) return {reason: 'no_usage_data'};
	const source = stats.species[sp.name] || stats.species[sp.baseSpecies] ? 'format' : 'fallback';
	const legalAbilities = new Set(Object.values(sp.abilities).map(a => Dex.toID(a)));
	let abilities = mon.ability ? [mon.ability] : ranked(st.abilities, a => legalAbilities.has(a)).map(a => Dex.abilities.get(a).name).slice(0, 3);
	if (!abilities.length) abilities = Object.values(sp.abilities).slice(0, 3);
	// Formes that need a move or item to exist (Keldeo-Resolute, Ogerpon masks) get it first, flagged imputed.
	const required = sp.requiredItem || (sp.requiredItems && sp.requiredItems[0]);
	const items = mon.item ? [mon.item] : required ? [required]
		: [...ranked(st.items).map(i => Dex.items.get(i).name).filter(Boolean).slice(0, 6), ''];
	const teras = mon.tera ? [mon.tera] : ranked(st.teras).map(t => Dex.types.get(t).name).filter(Boolean).slice(0, 3);
	if (!teras.length) teras.push(sp.types[0]);
	const spreads = ranked(st.spreads).slice(0, 4);
	if (!spreads.length) spreads.push('Serious:0/0/0/0/0/0');
	const moveCands = ranked(st.moves).map(m => Dex.moves.get(m).name).filter(Boolean);
	const revealed = mon.moves.map(m => Dex.moves.get(m).name || m);
	const reqMove = sp.requiredMove && !revealed.includes(sp.requiredMove) && revealed.length < 4 ? [sp.requiredMove] : [];
	let attempts = 0;
	const check = set => { attempts++; return validator.validateSet(structuredClone(set), {}); };
	for (const ability of abilities.length ? abilities : ['']) for (const item of items) for (const teraType of teras) for (const spread of spreads) {
		if (attempts >= MAX_ATTEMPTS) return {reason: 'completion_search_exhausted', attempts};
		const [nature, evs] = spread.split(':');
		const ev = evs.split('/').map(Number);
		const base = {name: sp.name, species: sp.name, level: mon.level, gender: mon.gender, item, ability, nature, teraType,
			evs: {hp: ev[0], atk: ev[1], def: ev[2], spa: ev[3], spd: ev[4], spe: ev[5]}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}, moves: []};
		let moves = [...revealed, ...reqMove];
		if (moves.length && check({...base, moves})) continue;
		for (const mv of moveCands) {
			if (moves.length >= 4) break;
			if (moves.includes(mv)) continue;
			if (!check({...base, moves: [...moves, mv]})) moves = [...moves, mv];
		}
		if (!moves.length) continue;
		const set = {...base, moves};
		return {set, attempts, source, imputed: {ability: !mon.ability, item: !mon.item, tera: !mon.tera, nature: true, evs: true,
			ivs: true, moves: moves.map((_, i) => i >= revealed.length)}};
	}
	// Diagnosis: the validator's verdict on the revealed fields alone (first candidate ability, revealed or no item).
	const probe = {name: sp.name, species: sp.name, level: mon.level, gender: mon.gender, item: mon.item || '',
		ability: abilities[0] || '', teraType: teras[0], nature: 'Serious', evs: {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84},
		ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31},
		moves: revealed.length ? [...revealed, ...reqMove] : moveCands.slice(0, 1)};
	return {reason: 'no_legal_completion', attempts, problems: validator.validateSet(structuredClone(probe), {})};
}

/** Whole seat: canonical species, family key, revealed sets, completion, team-level validation. */
export function seat(s, stats, sim, validator) {
	const {Dex} = sim;
	const out = {issues: [...new Set(s.issues)]};
	if (s.mons.length !== 6) return {...out, reason: 'incomplete_six_slot_preview'};
	const species = [];
	for (const m of s.mons) {
		const name = m.preview.endsWith('-*') ? m.species : m.preview;
		const sp = name && Dex.species.get(name);
		if (!sp || !sp.exists) return {...out, reason: m.preview.endsWith('-*') ? 'wildcard_forme_unresolved' : 'unknown_species'};
		species.push(sp.name);
		m.species = sp.name;
	}
	if (new Set(species).size !== 6) return {...out, reason: 'duplicate_species'};
	out.species = species;
	out.familySha256 = sha([...species].sort().join('|'));
	out.illusionRisk = species.some(x => Dex.species.get(x).abilities[0] === 'Illusion');
	out.revealed = s.mons.map(m => ({species: m.species, level: m.level, gender: m.gender, moves: m.moves, item: m.item,
		ability: m.ability, tera: m.tera}));
	const contradictions = [];
	s.mons.forEach((m, i) => {
		if (m.moves.length > 4) contradictions.push(`${i}:more_than_four_moves`);
		for (const c of new Set(m.conflicts)) contradictions.push(`${i}:${c}_conflict`);
	});
	if (out.issues.length) contradictions.push(...out.issues);
	if (contradictions.length) return {...out, reason: 'revealed_contradiction', contradictions};
	const sets = [], imputed = [];
	for (const m of s.mons) {
		const c = complete(m, stats, sim, validator);
		if (!c.set) return {...out, reason: c.reason, failedSpecies: m.species, problems: c.problems || null};
		sets.push(c.set); imputed.push({...c.imputed, source: c.source});
	}
	const problems = validator.validateTeam(structuredClone(sets));
	out.imputed = imputed;
	out.sets = sets.map(x => ({species: x.species, item: x.item, ability: x.ability, teraType: x.teraType, nature: x.nature,
		evs: x.evs, moves: x.moves}));
	out.packed = sim.Teams.pack(sets);
	if (problems) return {...out, reason: 'team_invalid_in_process', problems};
	return out;
}

export function processRecord(rec, stats, sim, validator) {
	const seats = extract(rec.log, sim.Dex);
	const out = {id: rec.id, seats: {}};
	for (const k of SIDES) out.seats[k] = seat(seats[k], stats, sim, validator);
	if (rec.truth) out.truthSets = Object.fromEntries(SIDES.map(k => [k, sim.Teams.unpack(rec.truth[k])]));
	return out;
}

async function main() {
	const [psdir, statsPath] = process.argv.slice(2);
	const sim = loadSim(psdir);
	const stats = JSON.parse(readFileSync(statsPath, 'utf8'));
	const validator = sim.TeamValidator.get('gen9uu');
	const rl = createInterface({input: process.stdin, crlfDelay: Infinity});
	for await (const line of rl) {
		if (!line.trim()) continue;
		const rec = JSON.parse(line);
		let out;
		try { out = processRecord(rec, stats, sim, validator); } catch (e) { out = {id: rec.id, error: String(e && e.message || e)}; }
		process.stdout.write(JSON.stringify(out) + '\n');
	}
}

if (import.meta.url === `file://${process.argv[1]}`) await main();
