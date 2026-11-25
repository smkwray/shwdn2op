// preview_gate.py helper: each team plays itself in the pinned simulator up to team preview. stdin: JSON [{family, packed}]
// (a packed team or a Showdown export). Each team is first prepared as execution prepares it (native_team.mjs: import,
// gen9uu validation, pack), so the preview shows the roster the games play. stdout: one JSON line per team, {family, lines}
// with p1's own stream (what the worker's private channel receives) up to and including its team-preview request, or
// {family, problems} for a team the validator refuses. Usage: node preview_gate.mjs SHOWDOWN_DIR
import fs from 'node:fs';
import { preparer, simulator } from './native_team.mjs';
const [ps] = process.argv.slice(2);
const sim = simulator(ps);
const { BattleStream, getPlayerStreams } = sim;
const prepare = preparer(sim);
for (const { family, packed: given } of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  const { packed, problems } = prepare(given);
  if (problems) { process.stdout.write(JSON.stringify({ family, problems }) + '\n'); continue; }
  const streams = getPlayerStreams(new BattleStream()); const lines = [];
  const reader = (async () => {
    for await (const chunk of streams.p1) {
      lines.push(...chunk.split('\n'));
      if (lines.some((l) => l.startsWith('|request|') && l.includes('"teamPreview":true'))) break;
    }
  })();
  const player = (p) => `>player ${p} ${JSON.stringify({ name: p, team: packed })}`;
  await streams.omniscient.write(`>start {"formatid":"gen9uu"}\n${player('p1')}\n${player('p2')}`);
  await reader;
  process.stdout.write(JSON.stringify({ family, lines }) + '\n');
  await streams.omniscient.writeEnd();
}
