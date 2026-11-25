/** The companion's own displayed pick for offline comparisons: JSON lines in, one shown action ID per line out.
 * {"distribution": {actionId: p}, "sampledId": id}            -> liveMetamon.ts shownPick (moves, switches, Tera)
 * {"lead": <worker leadModel field>, "orders": ["123456", ...]} -> metamon.ts mapMetamonLead, then shownPick (team preview)
 * Usage: node --import tsx scripts/uu_eval/shown_pick.mts FORBIDDEN_DIR < cases.jsonl
 */
import path from 'node:path';
import readline from 'node:readline';

const forbidden = path.resolve(process.argv[2] ?? 'missing-forbidden-dir');
// Isolation before app modules capture config: the owner's history and curated stores are never opened.
process.env.LOCAL_INTEL_STORE_PATH = path.join(forbidden, 'FORBIDDEN-history.json');
process.env.EXTERNAL_CURATED_STORE_PATH = path.join(forbidden, 'FORBIDDEN-curated.json');
const { shownPick } = await import('../../apps/companion/src/battle-agent/liveMetamon.js');
const { mapMetamonLead } = await import('../../apps/companion/src/battle-agent/metamon.js');

for await (const line of readline.createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  const c = JSON.parse(line);
  if (c.lead) {
    const actions = c.orders.map((order: string) => ({ id: `team:${order}`, kind: 'team', actorSlot: 1,
      teamSpec: [...order].map(Number), choice: `team ${order}`, legality: 'certain', label: order }));
    const lead = mapMetamonLead(c.lead, actions as any);
    if (lead.status !== 'ok') throw new Error(`lead model unavailable: ${lead.reason}`);
    process.stdout.write(JSON.stringify(shownPick(lead.distribution, actions[0].id).actionId) + '\n');
  } else {
    process.stdout.write(JSON.stringify(shownPick(c.distribution, c.sampledId).actionId) + '\n');
  }
}
