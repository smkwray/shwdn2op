// The team preparation every screen stage shares, done as execution does it (apps/companion/src/battle-agent/simulator.ts):
// the pinned simulator's Teams.import, its TeamValidator('gen9uu') (which may change a species, e.g. a battle-only forme to
// its starting forme, or Keldeo with Secret Sword to Keldeo-Resolute), then Teams.pack. The roster is the species a battle
// initializes from that packed team (Dex.species.get(set.species || set.name) for each unpacked set).
//
// As a module (preview_gate.mjs): preparer(simulator(SHOWDOWN_DIR)) -> (text) => {packed, species} | {problems}.
// As a script (progress_screen.py): node native_team.mjs SHOWDOWN_DIR < JSON [text, ...] > JSON [{species} | {problems}, ...]
import fs from 'node:fs'; import path from 'node:path'; import { createRequire } from 'node:module'; import { fileURLToPath } from 'node:url';

export const simulator = (ps) => createRequire(path.join(ps, 'package.json'))(path.join(ps, 'dist/sim/index.js'));

export function preparer({ Dex, Teams, TeamValidator }) {
  const validator = new TeamValidator('gen9uu');
  return (text) => {
    const team = Teams.import(text);
    if (!team?.length) return { problems: ['empty or unreadable team'] };
    const problems = validator.validateTeam(team);
    if (problems?.length) return { problems };
    const packed = Teams.pack(team);
    return { packed, species: Teams.unpack(packed).map((set) => Dex.species.get(set.species || set.name).name) };
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const prepare = preparer(simulator(process.argv[2]));
  const teams = JSON.parse(fs.readFileSync(0, 'utf8')).map((text) => {
    const { species, problems } = prepare(text);
    return problems ? { problems } : { species };
  });
  process.stdout.write(JSON.stringify(teams) + '\n');
}
