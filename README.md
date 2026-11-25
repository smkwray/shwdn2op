<h1>
  <img src="logo.png" alt="shwdn2op logo" width="56" />
  shwdn2op
</h1>

`shwdn2op` (Showdown second opinion) is a local advisor for Pokémon Showdown Gen 9 UnderUsed (UU) singles. A Chromium Manifest V3 (MV3) extension sends the battle to a companion server on your machine and shows its notes under Showdown's own move and switch buttons: the pick of [Metamon](https://github.com/UT-Austin-RPL/metamon)'s Kakuna policy (epoch 34), with damage ranges, speed order, threats and the opponent's likely set.

It is advisory only: it never clicks, sends a choice or plays for you. Gen 9 UU is outside Kakuna's training data, and no fine-tuned model has been shown to play it better. The Python runtime, Metamon and the Kakuna weights are not included; without them, only the damage, speed, threat and set notes appear. The model needs an NVIDIA (CUDA) GPU, an AMD (ROCm) GPU on Windows, or Apple silicon through MLX. Only Chrome-family browsers are tested.

## What it shows in battle

- Metamon's pick: its most probable action with the probability, a close runner-up, and its best action of the other kind (a switch beside a move pick, or the reverse).
- Warnings: one short line for each likely mistake, with details in the tooltip. Warnings never change the pick.
- Speed, damage and threats: the expected move order, damage ranges (hover a move to see its range against every opposing Pokémon seen so far) and the opponent's threatening replies.
- Likely set: the opponent's revealed details plus likely items, abilities, Tera types and moves, drawn from your own battle history and, if you supply one, a monthly Smogon usage file.
- Usual lead: at team preview, the lead most often chosen with your team.

Each section appears as soon as it is ready, and an unavailable section says why. Metamon advice appears only in Gen 9 UU battles. Unrevealed information is shown as an assumption, never as fact.

If you play in events with anti-ghosting rules, do not use live advice tools during those events.

## Quick start

You need Node 22.18 or later.

```bash
npm install
npm run companion:dev
```

The companion listens on `http://127.0.0.1:6127`. Started this way it shows only the deterministic notes. To add Metamon's pick, describe your worker runtime in a launch file and start the companion with it, giving the launch file's path relative to the checkout (the script needs zsh). Stop the development server with Ctrl-C first; the launcher does not stop it:

```bash
mkdir -p tmp
zsh scripts/start_companion.sh LAUNCH_JSON
```

The script builds the companion, restarts an instance previously started with this launcher, and logs to `tmp/companion-live.log`. The launch file follows `launchSchema` in [`apps/companion/src/battle-agent/liveMetamon.ts`](apps/companion/src/battle-agent/liveMetamon.ts), and `args` must contain `{seed}`. The paths below are placeholders for your own runtime and checkpoint:

```json
{
  "command": "tmp/metamon-port/.venv/bin/python",
  "args": ["scripts/metamon-worker.py", "--checkpoint", "PATH/TO/kakuna_epoch_34.pt", "--seed", "{seed}", "--seed-per-side"],
  "workerSha256": "SHA-256 OF scripts/metamon-worker.py",
  "maxWorkers": 1
}
```

To build the runtime, see [`vendor/metamon/README.md`](vendor/metamon/README.md) (the project's MIT fork of Metamon, assembled by `vendor/metamon/assemble.py`) and the live ports for Apple silicon ([`scripts/metamon_port/README-live-mlx.md`](scripts/metamon_port/README-live-mlx.md)) and Windows GPUs ([`scripts/metamon_port/amd/README.md`](scripts/metamon_port/amd/README.md)).

Then load the extension:

1. Open `chrome://extensions` (or `vivaldi://extensions`) and turn on Developer mode.
2. Click Load unpacked and select `apps/extension`.
3. Open [Pokémon Showdown](https://play.pokemonshowdown.com/) and start or join a battle.
4. The extension popup shows whether the companion is reachable and turns the advice on or off. Alt+Shift+S shows or hides the extension's windows.

If the companion is unreachable, the notes say so instead of showing stale advice.

## Local data

The companion keeps your battle history in `.local-data/` and, by default, saves a replay of each finished battle to `replays/`. Both stay in the checkout and are gitignored.

## Battle agent and offline matches

A separate battle agent plays local simulated matches using the same battle state and legal actions; it never plays on the Showdown server. Players can be `deterministic`, `random`, `metamon`, `luna` (GPT-6 Luna) or `sonnet` (Claude Sonnet 5.5) through OpenCode, `claude-sonnet` through Claude Code, or `grok` through the Grok CLI. The default match makes no model calls; model players use your own CLI sign-in and provider usage.

```bash
npm run battle-agent:sim -- --output /tmp/shwdn2op-local-match
npm run battle-agent:sim -- --p1 sonnet --p2 luna --max-turns 100 --output /tmp/shwdn2op-model-match
npm run battle-agent:decide -- --model luna    # one advisory decision for a sample frame
```

Simulated results do not establish playing strength. `--help` lists every option; the [companion README](apps/companion/README.md#battle-agent) documents retries, fallbacks and prompt variants.

## Pokémon MCP server

`apps/pokemon-mcp` is an optional local [Model Context Protocol](https://modelcontextprotocol.io/) server with a small starter set of Pokémon data (species, moves, type effectiveness and common sets).

```bash
npm run mcp:serve
```

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `COMPANION_HOST` | `127.0.0.1` | Bind address |
| `COMPANION_PORT` | `6127` | Listen port |
| `SHWDN2OP_METAMON_LIVE_LAUNCH` | unset | Launch file for live Metamon advice; `scripts/start_companion.sh` sets it |
| `MOVE_PRIOR_DESCRIPTOR` | unset | Descriptor of a monthly Smogon usage file for likely sets ([format](apps/companion/README.md#explicit-offline-monthly-move-priors)) |

The companion also keeps an older `/api/analyze` endpoint that sends a snapshot to a local `codex`, `claude` or `gemini` CLI. The extension does not use it; see the [companion README](apps/companion/README.md#providers).

## Evaluation

`npm run replay:extract` and `npm run replay:eval` measure how often the deterministic recommender agrees with actions in saved replays; agreement is not playing strength. Candidate models are compared with Kakuna in paired self-play games, described in [`scripts/uu_eval/README.md`](scripts/uu_eval/README.md) and [`scripts/uu_selfplay/README.md`](scripts/uu_selfplay/README.md).

## Limitations

- Candidate scores, warnings and confidence labels are heuristics, not calibrated win probabilities.
- When a battle's identity is ambiguous or a mechanic is unsupported, advice is withheld with a reason.
- Only Gen 9 singles is supported; doubles and multi battles report that they are unsupported.
- The MCP server covers a small subset of Pokémon data.

## Development

```bash
npm test
(cd scripts/uu_eval && python3 -m unittest)    # needs numpy and psutil
```

## Project structure

```
apps/
  extension/        Chromium MV3 extension (load unpacked)
  companion/        Local Fastify server: battle state, deterministic analysis, Metamon worker, battle agent
  pokemon-mcp/      Optional MCP server for Pokémon data
packages/schemas/   JSON schemas for battle snapshots and analysis results
examples/           Sample snapshots, teams and raw protocol frames
scripts/            Companion launcher, replay tools, Metamon ports, self-play and evaluation
vendor/metamon/     MIT fork of Metamon used by the model worker
```

## License

MIT. See [LICENSE](LICENSE). `vendor/metamon` keeps Metamon's MIT license.
