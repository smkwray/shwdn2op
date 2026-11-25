"""Generation-3 progress screens: why each behavior matters for a screen that may stop or choose an arm. Synthetic data only."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'uu_selfplay'))
import attempt  # noqa: E402
import progress_screen as ps  # noqa: E402
from actor_ensemble import policy_id  # noqa: E402

H = lambda text: hashlib.sha256(text.encode()).hexdigest()
ARMS3 = ['H34', 'CLEAN', 'SELECTED']
# Blocks are built under the repo's pinned simulator (npm ci), which prepares every team as a game does. The screens' teams
# are the legal gen9uu examples shipped with the repo, each with the roster a battle initializes from it after validation,
# written out here rather than derived by the code under test. Validation normalizes two of them, which must still build:
# UU01's Greninja (Battle Bond) starts as Greninja-Bond, and UU04's Keldeo knows Secret Sword, so it starts as
# Keldeo-Resolute; the same UU04 team with Hydro Pump keeps a plain Keldeo.
ROOT = Path(__file__).resolve().parents[2]
PS, NODE = ROOT / 'node_modules/pokemon-showdown', shutil.which('node')
EXAMPLES = ROOT / 'examples'
ORIGINAL = (EXAMPLES / 'gen9uu-original-reconstruction.txt').read_text()
BANK = [t.strip() + '\n' for t in re.split(r'^===.*$', (EXAMPLES / 'gen9uu-opponent-bank.txt').read_text(), flags=re.M) if t.strip()]
KELDEO = BANK[3].replace('- Secret Sword\n', '- Hydro Pump\n')
TEAMS = dict(early=[('Arcanine-Hisui|Donphan|Fezandipiti|Mamoswine|Slowking|Thundurus', ORIGINAL),
                    ('Conkeldurr|Donphan|Hydrapple|Keldeo|Metagross|Thundurus', KELDEO),
                    ('Greninja-Bond|Mew|Mimikyu|Scizor|Slither Wing|Thundurus-Therian', BANK[0]),
                    ('Azumarill|Ninetales-Alola|Revavroom|Slither Wing|Thundurus-Therian|Weavile', BANK[1])],
             final=[('Conkeldurr|Donphan|Hydrapple|Keldeo-Resolute|Metagross|Thundurus', BANK[3]),
                    ('Excadrill|Hippowdon|Houndstone|Hydrapple|Mandibuzz|Rotom-Wash', BANK[2]),
                    ('Heatran|Latios|Lokix|Mandibuzz|Rotom-Wash|Sandy Shocks', BANK[4]),
                    ('Blissey|Clodsire|Mandibuzz|Skarmory|Skeledirge|Weavile', BANK[5])])
# What execution makes of a team, independently of the code under test: the collector simulator's steps (Teams.import,
# TeamValidator('gen9uu'), Teams.pack) and the Pokemon a native Battle initializes from the packed team.
EXECUTED = ('const {Teams,TeamValidator,Battle}=require(process.argv[1]);const v=new TeamValidator("gen9uu");'
            'console.log(JSON.stringify(JSON.parse(require("fs").readFileSync(0,"utf8")).map(t=>{const team=Teams.import(t);'
            'const imported=team.map(s=>s.species);const problems=v.validateTeam(team);if(problems)return {imported,problems};'
            'const packed=Teams.pack(team);const b=new Battle({formatid:"gen9uu"});b.setPlayer("p1",{team:packed});'
            'b.setPlayer("p2",{team:packed});return {imported,size:team.length,species:b.p1.pokemon.map(p=>p.species.name)};})))')
PREVIEW = Path(ps.__file__).resolve().parent / 'preview_gate.mjs'


def executed(texts):
    """[{imported, size, species}] per team (imported: the species Teams.import names before validation), or problems."""
    done = subprocess.run([NODE, '-e', EXECUTED, str(PS / 'dist/sim/index.js')], input=json.dumps(texts), capture_output=True,
                          text=True, check=True)
    return json.loads(done.stdout)


def previewed(teams):
    """Family -> p1's species in the team-preview stream the real preview helper produces for each team."""
    done = subprocess.run([NODE, str(PREVIEW), str(PS)], input=json.dumps([dict(family=f, packed=t) for f, t in teams.items()]),
                          capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    return {r['family']: sorted(l.split('|')[3].split(',')[0] for l in r.get('lines', []) if l.startswith('|poke|p1|'))
            for r in rows}


def simulator_digest():
    """The digest of the repo's simulator, as the registration's bindings would pin it; the suite needs that simulator."""
    if not (NODE and (PS / 'dist/sim/index.js').is_file()):
        raise RuntimeError(f'progress-screen blocks need node and {PS} (run npm ci)')
    return ps.package_digest(PS)


def expected_slot(families, seed, repeat, index, seat):
    """The registered rule, derived here independently of the implementation."""
    n = len(families)
    slot = f'r{repeat}-f{index}-{seat}'
    away = families[(index + 1 + repeat % (n - 1)) % n]
    return slot, away, int.from_bytes(hashlib.sha256(f'{seed}:{slot}'.encode()).digest()[:4], 'big') >> 1


class Registration:
    """A complete synthetic registration under a scratch project root: 4 families per screen, 3 early and 6 final repeats,
    10 updates per epoch, early = epoch 1, final = epoch 3 (40 updates)."""

    def __init__(self, root, teams=TEAMS):
        self.root = Path(root)
        self.simulator = simulator_digest()
        self.texts = {key: text for rows in teams.values() for key, text in rows}
        self.screens = {screen: [dict(family=H(key), key=key) for key, _ in rows] for screen, rows in teams.items()}
        self.e34 = self.write_bytes('assets/e34.pt', b'e34 weights')
        self.base_sha = attempt.sha(self.e34)
        members = [dict(name=n, path=str(self.write_bytes(f'assets/{n}.pt', n.encode())), epoch=e, sha256=H(n))
                   for n, e in (('m1', 4), ('m2', 7))]
        for m in members:
            m['sha256'] = attempt.sha(m['path'])
        self.worker = attempt.sha(self.write_bytes('base/runtime/scripts/metamon-worker.py', b'registered worker'))
        files = {
            'draft': dict(slots=dict(early=dict(repeats=2, seed=11, homeArms=['e34', 'clean@early', 'selected@early']),
                                     final=dict(repeats=4, seed=12, homeArms=['e34', 'v1', 'clean@final', 'selected@final'])),
                          checkpoints=dict(early=dict(epoch=1, updates=20))),
            'binding': dict(screens=dict(early=4, final=4),
                            slotsChange=dict(early=dict(repeatsFrom=2, repeatsTo=3, slots=24),
                                             final=dict(repeatsFrom=4, repeatsTo=6, slots=48))),
            'families': dict(screens=self.screens),
            'budget': dict(change=dict(bindingRevision=dict(costTable=dict(rows=[[0, 72, 0], [1, 72, 144], [2, 72, 192]])))),
            'v1': dict(members=members),
            'bindings': dict(simulator=dict(nativeDistDataConfigDigest=dict(sha256=self.simulator)),
                             observationBackend=dict(worker=dict(sha256=self.worker), metamonFork=dict(treeSha256='tree'))),
            'identity:clean': dict(arm='clean', purpose='generation', stepsPerEpoch=10, updates=40, **self.gins('clean')),
            'identity:selected': dict(arm='selected', purpose='generation', stepsPerEpoch=10, updates=40, **self.gins('selected')),
            'pool': dict(families=[dict(sha256=r['family'], key=r['key'], representative=f'teams/uu_dev_v1/gen9uu/{r["family"][:8]}.team')
                                   for s in self.screens.values() for r in s]),
        }
        self.pins = {}
        for name, value in files.items():
            self.pins[name] = self.write_json(f'reg/{name.replace(":", "-")}.json', value)
        self.pins['progressMaster'] = self.write_json('reg/progress-master.json', dict(progressFamilies=dict(
            result=dict(sha256=self.pins['families'][1]), binding=dict(sha256=self.pins['binding'][1]), screens=self.screens)))
        self.runtime = self.root / 'training-runtime'
        producer = self.write_bytes('training-runtime/kit/export_candidate.py', b'# fake producer, never executed\n')
        self.pins['trainingRuntime'] = self.write_json('training-runtime/manifest.json', dict(files={'kit/export_candidate.py': attempt.sha(producer)}))
        self.pool = self.root / 'team-pool'
        for row in files['pool']['families']:
            self.write_bytes(f"team-pool/{row['representative']}", self.team_text(row['key']).encode())
        self.write_json('team-pool/manifest.json', files['pool'])
        self.pins['pool'] = ('team-pool/manifest.json', attempt.sha(self.pool / 'manifest.json'))
        self.members = [dict(m, policyId=f'metamon:UUFinetuned:{Path(m["path"]).stem}:{m["epoch"]}') for m in members]
        lead = self.write_bytes('assets/lead.pt', b'lead')
        self.base = self.root / 'base'
        self.write_bytes('base/runtime/scripts/x.py', b'x')
        self.write_json('base/runtime-manifest.json', {'scripts/x.py': H('x'), 'scripts/metamon-worker.py': self.worker})
        self.settings = dict(projectRoot=str(self.root), nativeRoot=str(self.root), e34=dict(path=str(self.e34), sha256=self.base_sha),
                             members=self.members, candidatePolicyId=policy_id(self.members), source='/src', nodeModules='/nm',
                             lead=dict(path=str(lead), sha256=attempt.sha(lead)), python='/py', environment={}, lanes=2,
                             resources=dict(minimumAvailableGiB={'2': 27}))
        self.settings_path = self.root / self.write_json('settings.json', self.settings)[0]

    def team_text(self, key):
        """The registered family's legal Showdown export."""
        return self.texts[key]

    def representative(self, family):
        """The pool file of a registered family."""
        entries = {r['sha256']: r for r in json.loads((self.pool / 'manifest.json').read_bytes())['families']}
        return self.pool / entries[family]['representative']

    def block(self, screen, out):
        return ps.block(screen, self.pool, out, PS, NODE, self.root, self.pins)

    def registration_file(self, **drift):
        """The private registration manifest for the synthetic registry, written under the scratch root."""
        path = self.root / 'registration.json'
        path.write_text(json.dumps(dict(schema=ps.REGISTRATION_SCHEMA, inputs={k: list(v) for k, v in self.pins.items()}), indent=1))
        return path, attempt.sha(path)

    def gins(self, arm):
        base, train = self.write_bytes('plan/base-window.gin', b'base'), self.write_bytes(f'plan/train-{arm}.gin', arm.encode())
        return dict(baseGin=dict(path=str(base), sha256=attempt.sha(base)), gin=dict(path=str(train), sha256=attempt.sha(train)))

    def write_bytes(self, rel, data):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def write_json(self, rel, value):
        path = self.write_bytes(rel, json.dumps(value, indent=1).encode())
        return (rel, attempt.sha(path))

    def checkpoint(self, arm, epoch, updates, identity=None):
        """A training run folder with a ready checkpoint at this epoch, as the trainer publishes it."""
        folder = self.root / f'train-{arm}/g3-{arm}/ckpts/policy_weights'
        weights = self.write_bytes(f'train-{arm}/g3-{arm}/ckpts/policy_weights/policy_epoch_{epoch}.pt', f'{arm} {epoch}'.encode())
        self.write_json(f'train-{arm}/g3-{arm}/ckpts/policy_weights/policy_epoch_{epoch}.ready.json',
                        dict(epoch=epoch, nextEpoch=epoch + 1, updates=updates, policyBytes=weights.stat().st_size,
                             identity=identity or self.pins[f'identity:{arm}'][1]))
        return folder

    def fake_export(self, argv, env, stdout, stderr, check):
        """Stands in for export_candidate.py: writes the canonical export and its receipt as the producer does."""
        checkpoint, epoch, out = Path(argv[2]), int(argv[3]), Path(argv[4])
        if (env['UU_FT_RUN'], env['UU_FT_EPOCH'], Path(env['UU_FT_CKPT_DIR']) / env['UU_FT_RUN'] / 'ckpts/policy_weights') != (
                checkpoint.parents[2].name, str(epoch), checkpoint.parent) or not env['UU_FT_GIN'].endswith('.gin'):
            raise AssertionError('the registry could not rebuild this run from the export environment')
        out.write_bytes(b'exported ' + checkpoint.read_bytes())
        Path(str(out) + '.receipt.json').write_text(json.dumps(dict(
            source_sha256=attempt.sha(checkpoint), epoch=epoch, output_sha256=attempt.sha(out), base_sha256=self.base_sha,
            output_tensors=642, key_shape_dtype_check=True)))

    def export(self, arm, screen):
        d = ps.design(ps.registered(self.root, self.pins), screen, self.pins)
        folder = self.checkpoint(arm, d['epoch'], d['updates'])
        with unittest.mock.patch.object(ps, 'BASE_SHA', self.base_sha):
            return ps.export(arm, screen, folder, self.root / 'exports', self.runtime, self.e34, project=self.root,
                             pins=self.pins, runner=self.fake_export)

    def gate(self, screen_dir, **change):
        block = screen_dir / 'block/block.json'
        receipt = dict(schema='uu-lead-preview-gate@1', ok=True, bad={}, teams=4, manifestSha256=attempt.sha(block),
                       runtimeVerified=True, runtimeManifestSha256=attempt.sha(self.base / 'runtime-manifest.json'),
                       simulatorDigest=self.simulator, sourceTreeSha256='tree') | change
        return self.root / self.write_json(f'{screen_dir.name}-gate.json', receipt)[0]

    def configure(self, screen, exports, early_verdict=None, failed=None, gate=None, deviation=None):
        screen_dir = self.root / screen
        if not (screen_dir / 'block').exists():
            self.block(screen, screen_dir / 'block')
        with unittest.mock.patch.object(ps, 'BASE_SHA', self.base_sha):
            ps.configure(screen, screen_dir, self.settings_path, self.base, screen_dir / 'block', gate or self.gate(screen_dir),
                         exports, 2, early_verdict, failed, deviation, self.root, self.pins)
        return screen_dir


def play(screen_dir, outcome):
    """Simulate a finished run: every unit COMPLETE and one record per scheduled game. outcome(row) -> winner, 'failed' or
    'censored'. Then the controller's own terminal receipt."""
    run = Path(screen_dir) / 'run'
    cfg = json.loads((run / 'config.json').read_bytes())
    weights = {m['name']: m['sha256'] for m in json.loads((run / 'policies.json').read_bytes())}
    for unit in cfg['units']:
        rows = json.loads((run / 'unit-slots' / f"{unit['unit']}.json").read_bytes())
        worker = run / 'units' / unit['unit'] / 'worker-0'
        worker.mkdir(parents=True)
        started, games = [], []
        for row in rows:
            execution = dict(policySeed=row['policySeed'], families=row['families'],
                             actors={side: dict(name=n, sha256=weights[n]) for side, n in row['models'].items()})
            started.append(dict(id=row['id'], slot=row) | execution)
            result = outcome(row)
            game = dict(id=row['id'], status='completed', winner=result, errors=[], fallbacks=[], censored=False) | execution
            if result == 'failed':
                game.update(status='error', winner=None, errors=[dict(message='synthetic failure')])
            elif result == 'censored':
                game.update(status='truncated', winner=None, censored=True)
            games.append(game)
        (worker / 'games-started.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in started))
        (worker / 'games.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in games))
        attempt.dump(run / 'units' / f"{unit['unit']}.json", dict(unit=unit['unit'], phase='COMPLETE', games=unit['games']))
    attempt.terminal(run)


def home_wins(arms):
    """The named arms win every home game; every other arm loses every home game."""
    return lambda row: row['home'] if row['arm'] in arms else ('p2' if row['home'] == 'p1' else 'p1')


class SlotRule(unittest.TestCase):
    """Every home arm must face the identical opponent family, seat and seed in a slot, so a within-slot difference measures
    the policy and nothing else; the schedule must be exactly the registered one, so no slot can be chosen after the fact."""

    def test_schedule_is_the_registered_rule_with_identical_slots_for_every_arm(self):
        families = [H(f'x{i}') for i in range(5)]
        rows = ps.schedule(families, 2026110701, 6, ARMS3)
        self.assertEqual(len(rows), 5 * 6 * 2 * 3)
        by_slot = {}
        for row in rows:
            by_slot.setdefault(row['slot'], []).append(row)
        for r in range(6):
            for i, family in enumerate(families):
                for seat in ('p1', 'p2'):
                    slot, away, seed = expected_slot(families, 2026110701, r, i, seat)
                    other = 'p2' if seat == 'p1' else 'p1'
                    group = by_slot.pop(slot)
                    self.assertEqual(sorted(g['arm'] for g in group), sorted(ARMS3))
                    for g in group:
                        self.assertEqual((g['id'], g['home'], g['family'], g['policySeed'], g['families'], g['models']),
                                         (f"{slot}-{g['arm']}", seat, family, seed, {seat: family, other: away},
                                          {seat: g['arm'], other: ps.OPPONENT}))
        self.assertEqual(by_slot, {})

    def test_a_full_cycle_meets_every_other_family_once_per_seat_and_never_itself(self):
        families = [H(f'y{i}') for i in range(6)]
        rows = ps.schedule(families, 7, 5, ['H34'])
        meetings = {}
        for row in rows:
            home, away = row['families'][row['home']], row['families']['p2' if row['home'] == 'p1' else 'p1']
            self.assertNotEqual(home, away)
            meetings[(home, away, row['home'])] = meetings.get((home, away, row['home']), 0) + 1
        self.assertEqual(set(meetings.values()), {1})
        self.assertEqual(len(meetings), 6 * 5 * 2)

    def test_units_keep_every_arm_of_a_slot_together(self):
        rows = ps.schedule([H(f'z{i}') for i in range(4)], 3, 2, ARMS3)
        chunks = attempt.units(rows, 24, ARMS3)
        self.assertEqual([len(c) for c in chunks], [24, 24])
        with self.assertRaisesRegex(ValueError, 'every arm'):
            attempt.units(rows[1:] + rows[:1], 24, ARMS3)
        with self.assertRaisesRegex(ValueError, 'every arm'):
            attempt.units([r for r in rows if r['arm'] != 'SELECTED'], 24, ARMS3)


class Contrast(unittest.TestCase):
    """The estimate compares arms within the same slot, clustered by home family, and a missing game always counts against
    the arm under test: otherwise a failure-prone arm could look better by losing games."""

    def setUp(self):
        self.families = [H(f'c{i}') for i in range(4)]
        self.rows = ps.schedule(self.families, 5, 3, ['H34', 'CLEAN'])

    def scores(self, f):
        return {row['id']: f(row) for row in self.rows}

    def test_contrast_pairs_the_arm_with_its_comparator_in_the_same_slot_by_home_family(self):
        # CLEAN wins only when the home family is c0 (its comparator then loses); elsewhere both arms draw.
        c0 = self.families[0]
        scores = self.scores(lambda r: (1. if r['arm'] == 'CLEAN' else 0.) if r['family'] == c0 else .5)
        out = ps.contrast(self.rows, scores, 'CLEAN', 'H34', 5)
        self.assertEqual(out['exactMean'], Fraction(1, 4))
        self.assertEqual((out['pessimistic']['families'], out['pessimistic']['positiveFamilies'],
                          out['pessimistic']['zeroFamilies']), (4, 1, 3))
        self.assertEqual(out['slots'], 4 * 3 * 2)

    def test_missing_arm_games_score_zero_and_missing_comparator_games_score_one(self):
        first = self.rows[0]['slot']
        def score(row):
            if row['slot'] == first:
                return None  # both arms of one slot missing
            return .5
        out = ps.contrast(self.rows, self.scores(score), 'CLEAN', 'H34', 5)
        self.assertEqual(out['slots'], 24)
        self.assertEqual(out['completePairs'], 23)
        self.assertEqual(out['exactMean'], Fraction(-1, 6) / 4)  # one family: (-1 + 5 * 0) / 6; family means averaged over 4
        out = ps.contrast(self.rows, self.scores(lambda r: None if r['arm'] == 'H34' and r['slot'] == first else .5),
                          'CLEAN', 'H34', 5)
        self.assertEqual(out['exactMean'], Fraction(-1, 2) / 6 / 4)  # missing comparator scored 1 against an arm draw


def inference(mean, lower, upper):
    return dict(exactMean=Fraction(mean), pessimistic=dict(ci95=[lower, upper]))


class Rules(unittest.TestCase):
    """The registered rules decide stops and the one challenger; each boundary is applied exactly as written."""

    def test_early_stop_only_when_the_upper_bound_is_strictly_negative_and_both_stopped_ends_the_generation(self):
        out = ps.apply_rules('early', True, {'clean': {'e34': inference(0, -.2, 0.)}, 'selected': {'e34': inference(0, -.2, -1e-9)}},
                             ['clean', 'selected'], {})
        self.assertEqual((out['arms']['clean']['status'], out['arms']['selected']['status']), ('CONTINUES', 'STOPPED_E1'))
        self.assertEqual((out['eligibleForFinal'], out['finalScreen'], out['rule']), (['clean'], True, 'E1'))
        out = ps.apply_rules('early', True, {a: {'e34': inference(0, -.3, -.01)} for a in ps.TRAINED}, list(ps.TRAINED), {})
        self.assertEqual((out['eligibleForFinal'], out['finalScreen'], out['rule'], out['generationStops']), ([], False, 'E2', True))

    def test_an_invalid_screen_makes_every_arm_it_covers_ineligible(self):
        out = ps.apply_rules('early', False, {a: {'e34': inference(1, .5, .9)} for a in ps.TRAINED}, list(ps.TRAINED), {})
        self.assertEqual((out['eligibleForFinal'], out['finalScreen']), ([], False))
        out = ps.apply_rules('final', False, {a: {'e34': inference(1, .5, .9), 'v1': inference(1, .5, .9)} for a in ps.TRAINED},
                             list(ps.TRAINED), {})
        self.assertEqual((out['passing'], out['challenger'], out['rule']), ([], None, 'F3'))

    def test_f1_needs_all_three_conditions_at_their_exact_boundaries(self):
        cases = [((Fraction(1, 25), 1e-9, Fraction(1, 50)), True), ((Fraction(1, 25) - Fraction(1, 10**6), .1, 1), False),
                 ((1, 0., 1), False), ((1, .1, Fraction(1, 50) - Fraction(1, 10**6)), False)]
        for (e34, lower, v1), passes in cases:
            out = ps.apply_rules('final', True, {'clean': {'e34': inference(e34, lower, 1), 'v1': inference(v1, -1, 1)}}, ['clean'],
                                 {'selected': 'early verdict: STOPPED_E1'})
            self.assertEqual(out['arms']['clean']['status'], 'PASSES_F1' if passes else 'FAILS_F1', (e34, lower, v1))
            self.assertEqual(out['challenger'], 'clean' if passes else None)
            self.assertEqual(out['arms']['selected']['status'], 'INELIGIBLE')

    def test_f2_prefers_v1_margin_then_the_e34_lower_bound_then_clean(self):
        def pick(clean, selected):
            arms = {'clean': {'e34': inference(.1, clean[1], 1), 'v1': inference(clean[0], 0, 1)},
                    'selected': {'e34': inference(.1, selected[1], 1), 'v1': inference(selected[0], 0, 1)}}
            return ps.apply_rules('final', True, arms, ['clean', 'selected'], {})['challenger']
        self.assertEqual(pick((Fraction(5, 100), .02), (Fraction(61, 1000), .01)), 'selected')  # more than 0.01 apart
        self.assertEqual(pick((Fraction(5, 100), .01), (Fraction(6, 100), .02)), 'selected')  # within 0.01: lower bound
        self.assertEqual(pick((Fraction(6, 100), .02), (Fraction(5, 100), .03)), 'selected')
        self.assertEqual(pick((Fraction(6, 100), .02), (Fraction(5, 100), .02)), 'clean')  # still tied: clean
        self.assertEqual(pick((Fraction(5, 100), .02), (Fraction(6, 100), .02)), 'clean')

    def test_censoring_cap_is_two_percent_of_planned_games_inclusive(self):
        s = dict(screen='early', registration={}, design=dict(seed=1), arms=['H34', 'CLEAN'], playing=['clean'], excluded={},
                 harnessDeviations={})
        rows = ps.schedule([H(f'k{i}') for i in range(5)], 1, 5, ['H34', 'CLEAN'])  # 100 games
        scores = {r['id']: .5 for r in rows}
        for censored, valid in ((2, True), (3, False)):
            states = {r['id']: 'CENSORED' if k < censored else 'TERMINAL' for k, r in enumerate(rows)}
            out = ps.evaluate(s, rows, {k: (None if states[k] == 'CENSORED' else v) for k, v in scores.items()}, states)
            self.assertEqual((out['censoredGames'], out['validScreen']), (censored, valid))
        states = {r['id']: 'FAILED' if k < 3 else 'TERMINAL' for k, r in enumerate(rows)}
        out = ps.evaluate(s, rows, {k: (None if states[k] == 'FAILED' else v) for k, v in scores.items()}, states)
        self.assertEqual((out['validScreen'], out['nonCensoredMissingGames']), (True, 3))


class Bindings(unittest.TestCase):
    """Only the registered inputs and the exact screened checkpoints may run; a changed byte refuses before any game."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = Registration(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_registered_input_is_hash_bound(self):
        ps.registered(self.reg.root, self.reg.pins)
        for name, (rel, _) in self.reg.pins.items():
            path = self.reg.root / rel
            original = path.read_bytes()
            path.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, name):
                ps.registered(self.reg.root, self.reg.pins)
            path.write_bytes(original)

    def test_design_reads_the_registered_screen(self):
        reg = ps.registered(self.reg.root, self.reg.pins)
        early, final = (ps.design(reg, s, self.reg.pins) for s in ps.SCREENS)
        self.assertEqual((early['seed'], early['repeats'], early['epoch'], early['updates'], early['trained']),
                         (11, 3, 1, 20, ['clean', 'selected']))
        self.assertEqual((final['seed'], final['repeats'], final['epoch'], final['updates']), (12, 6, 3, 40))
        self.assertEqual(final['families'], [r['family'] for r in self.reg.screens['final']])
        reg['binding']['slotsChange']['early']['slots'] = 25
        with self.assertRaisesRegex(ValueError, 'slot count'):
            ps.design(reg, 'early', self.reg.pins)

    def test_export_requires_the_ready_record_of_the_registered_checkpoint(self):
        for arm, epoch, updates, identity, error in (('clean', 1, 30, None, 'Readiness'), ('clean', 1, 20, '0' * 64, 'Readiness')):
            folder = self.reg.checkpoint(arm, epoch, updates, identity)
            with unittest.mock.patch.object(ps, 'BASE_SHA', self.reg.base_sha), self.assertRaisesRegex(ValueError, error):
                ps.export(arm, 'early', folder, self.reg.root / 'exports', self.reg.runtime, self.reg.e34, project=self.reg.root,
                          pins=self.reg.pins, runner=self.reg.fake_export)
        record = json.loads(self.reg.export('clean', 'early').read_bytes())
        self.assertEqual((record['epoch'], record['updates'], record['policyId']), (1, 20, 'metamon:UUFinetuned:g3-clean:1'))
        self.assertEqual((record['environment']['UU_FT_GIN'], record['environment']['UU_FT_EPOCH']),
                         (str(self.reg.root / 'plan/train-clean.gin'), '1'))
        gin = self.reg.root / 'plan/train-selected.gin'
        gin.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'gin differs'):
            self.reg.export('selected', 'early')
        with self.assertRaises(FileExistsError):
            self.reg.export('clean', 'early')

    def test_configure_refuses_wrong_exports_settings_and_gates(self):
        clean, selected = self.reg.export('clean', 'early'), self.reg.export('selected', 'early')
        final_clean = self.reg.export('clean', 'final')
        with self.assertRaisesRegex(ValueError, 'not clean@early|duplicated'):
            self.reg.configure('early', [final_clean, selected])
        with self.assertRaisesRegex(ValueError, 'cover exactly'):
            self.reg.configure('early', [clean])
        with self.assertRaisesRegex(ValueError, 'Lead-preview gate'):
            screen_dir = self.reg.root / 'early'  # its block was built by the refused calls above
            self.reg.configure('early', [clean, selected], gate=self.reg.gate(screen_dir, teams=3))
        self.reg.settings_path = self.reg.root / self.reg.write_json('settings-bad.json', dict(self.reg.settings, members=self.reg.members[::-1]))[0]
        with self.assertRaisesRegex(ValueError, 'v1 members'):
            self.reg.configure('early', [clean, selected])

    def test_block_holds_the_screen_teams_and_the_preview_gate_reads_exactly_them(self):
        import preview_gate
        path = self.reg.block('final', self.reg.root / 'final/block')
        blk = json.loads(path.read_bytes())
        self.assertEqual(([r['family'] for r in blk['families']], blk['teamRoot']),
                         ([r['family'] for r in self.reg.screens['final']], 'teams/uu_dev_v1/gen9uu'))
        teams = preview_gate.teams(path)
        self.assertEqual(sorted(teams), sorted(r['family'] for r in self.reg.screens['final']))
        team = path.parent / 'pool' / blk['families'][0]['source']
        team.write_text(team.read_text() + 'changed')
        with self.assertRaisesRegex(ValueError, 'recorded hash'):
            preview_gate.teams(path)

    def test_a_substituted_source_team_is_refused_before_any_block_exists(self):
        # Why: the family digest is the digest of the roster, not of the representative file. A representative overwritten
        # with another valid team would otherwise be copied, hashed afresh, previewed and played under the registered
        # family's identity, and every later binding check (which compares labels and copied bytes) would agree.
        target = self.reg.representative(self.reg.screens['early'][0]['family'])
        original = target.read_text();target.write_text(self.reg.team_text(self.reg.screens['final'][0]['key']))
        out = self.reg.root / 'early' / 'block'
        with self.assertRaisesRegex(ValueError, "not that family's roster"):
            self.reg.block('early', out)
        self.assertFalse(out.exists(), 'no block output on a refused source team')
        target.write_text(original)
        self.reg.block('early', out)  # the unchanged pool still builds
        self.assertEqual(len(json.loads((out / 'block.json').read_bytes())['families']), 4)

    def refused_before_output(self, screen, pattern, reg=None):
        reg = reg or self.reg
        out = reg.root / screen / 'block'
        with self.assertRaisesRegex(ValueError, pattern):
            reg.block(screen, out)
        self.assertFalse(out.exists(), 'no block output on a refused team')
        self.assertEqual(attempt.sha(reg.pool / 'manifest.json'), reg.pins['pool'][1], 'the source manifest is unchanged')

    def test_a_legal_team_the_simulator_imports_as_another_roster_is_refused_before_any_block_exists(self):
        # Why: games play the roster the pinned simulator imports, and its Teams.import takes a set's species from the
        # header's FIRST parenthesis. 'Nick (Arcanine) (Arcanine-Hisui)' therefore plays Arcanine although its last
        # parenthesis names the registered Arcanine-Hisui. The team stays legal, so validation and the preview gate pass it,
        # and the copied bytes are hashed afresh; only a roster read the way the simulator reads it can refuse it. Here
        # the source manifest is unchanged and only the representative's one set differs.
        row = self.reg.screens['early'][0]
        target = self.reg.representative(row['family'])
        original = target.read_text()
        header = 'Nick (Arcanine) (Arcanine-Hisui) @ Choice Scarf'
        changed = re.sub(r'Arcanine-Hisui @ Choice Scarf\n(.+\n)+?\n', '\n'.join([
            header, 'Ability: Intimidate', 'Tera Type: Fire', 'EVs: 252 Atk / 4 SpD / 252 Spe', 'Jolly Nature', '- Protect',
            '- Flare Blitz', '- Close Combat', '- Extreme Speed', '', '']), original)
        self.assertEqual((changed.count(header), re.findall(r'\(([^()]+)\)', header)[-1]), (1, 'Arcanine-Hisui'))
        game = executed([changed])[0]
        self.assertEqual((game['size'], game.get('problems')), (6, None), 'the counterexample must be a legal six-member team')
        self.assertEqual('|'.join(sorted(game['species'])), 'Arcanine|Donphan|Fezandipiti|Mamoswine|Slowking|Thundurus')
        target.write_text(changed)
        self.refused_before_output('early', "plays as Arcanine\\|Donphan.*not that family's roster")
        target.write_text(original)
        blk = json.loads(self.reg.block('early', self.reg.root / 'early/block').read_bytes())  # the unchanged legal team builds
        self.assertEqual(blk['families'][0]['key'], row['key'])

    def test_a_legal_move_change_that_validation_turns_into_another_forme_is_refused_before_any_block_exists(self):
        # Why: execution validates a team before it packs it, and the validator rewrites some species: Keldeo that knows
        # Secret Sword becomes Keldeo-Resolute. Changing one move of the registered plain-Keldeo team therefore keeps every
        # imported name (a roster read before validation still matches) but the game starts with another roster.
        row = self.reg.screens['early'][1]
        target = self.reg.representative(row['family'])
        original = target.read_text()
        changed = original.replace('- Hydro Pump\n', '- Secret Sword\n')
        self.assertEqual(changed.count('- Secret Sword\n'), 1)
        game = executed([changed])[0]
        self.assertEqual((game['size'], game.get('problems')), (6, None), 'the changed team stays legal')
        self.assertEqual('|'.join(sorted(game['imported'])), row['key'], 'before validation it still names the registered roster')
        self.assertIn('Keldeo-Resolute', game['species'])
        target.write_text(changed)
        self.refused_before_output('early', "plays as .*Keldeo-Resolute.*not that family's roster")
        target.write_text(original)
        self.reg.block('early', self.reg.root / 'early/block')

    def test_a_battle_only_forme_is_refused_under_a_key_that_names_it_and_builds_under_its_starting_forme(self):
        # Why: Eiscue-Noice is battle-only (base Def/SpD/Spe 70/50/130 against Eiscue's 110/90/50); the validator starts it
        # as Eiscue. A registration naming Eiscue-Noice describes a roster no game plays, so its block is refused; the
        # registration stays authoritative (nothing relabels it), and the same team registered as Eiscue builds.
        eiscue = re.sub(r'Arcanine-Hisui @ Choice Scarf\n(.+\n)+?\n', '\n'.join([
            'Eiscue-Noice @ Sitrus Berry', 'Ability: Ice Face', 'Tera Type: Water', 'EVs: 252 Atk / 4 SpD / 252 Spe',
            'Jolly Nature', '- Belly Drum', '- Icicle Crash', '- Liquidation', '- Protect', '', '']), ORIGINAL)
        game = executed([eiscue])[0]
        self.assertEqual((game['size'], game.get('problems')), (6, None), 'the Eiscue-Noice team is legal')
        self.assertIn('Eiscue-Noice', game['imported'])
        self.assertEqual('|'.join(sorted(game['species'])), 'Donphan|Eiscue|Fezandipiti|Mamoswine|Slowking|Thundurus')
        for key, builds in (('Donphan|Eiscue-Noice|Fezandipiti|Mamoswine|Slowking|Thundurus', False),
                            ('Donphan|Eiscue|Fezandipiti|Mamoswine|Slowking|Thundurus', True)):
            with tempfile.TemporaryDirectory() as root:
                reg = Registration(root, dict(TEAMS, early=[(key, eiscue)] + TEAMS['early'][1:]))
                if builds:
                    blk = json.loads(reg.block('early', reg.root / 'early/block').read_bytes())
                    self.assertEqual(blk['families'][0]['key'], key)
                else:
                    self.refused_before_output('early', "plays as Donphan\\|Eiscue\\|.*not that family's roster", reg)

    def test_a_team_the_validator_refuses_never_enters_a_block(self):
        # Why: execution refuses an illegal team, so every game of its family would fail; the block refuses it first.
        target = self.reg.representative(self.reg.screens['early'][0]['family'])
        target.write_text(target.read_text().replace('- Rapid Spin\n', '- Spore\n'))
        self.assertTrue(executed([target.read_text()])[0]['problems'])
        self.refused_before_output('early', 'not a legal team')

    def test_the_block_roster_is_what_the_preview_shows_and_a_game_initializes(self):
        # Why: the preview gate certifies the lead model's inputs on the teams the games play, and the family labels every
        # game; all three must describe one roster, including a team the validator normalizes (UU04's Keldeo-Resolute).
        import preview_gate
        path = self.reg.block('final', self.reg.root / 'final/block')
        teams = preview_gate.teams(path)
        blk = json.loads(path.read_bytes())
        games = dict(zip(teams, executed(list(teams.values()))))
        shown = previewed(teams)
        for r in blk['families']:
            self.assertEqual(('|'.join(shown[r['family']]), '|'.join(sorted(games[r['family']]['species']))), (r['key'], r['key']))
        normalized = [r for r in blk['families'] if 'Keldeo-Resolute' in r['key']]
        self.assertEqual(len(normalized), 1)
        self.assertNotIn('Keldeo-Resolute', teams[normalized[0]['family']], 'the team text itself names plain Keldeo')

    def test_only_the_registered_simulator_reads_the_teams(self):
        # Why: the roster check is only as good as the importer it runs; another simulator build may read headers
        # differently, so block() refuses any simulator whose digest is not the registration's binding, before any output.
        bindings = json.loads((self.reg.root / self.reg.pins['bindings'][0]).read_bytes())
        bindings['simulator']['nativeDistDataConfigDigest']['sha256'] = '0' * 64
        self.reg.pins['bindings'] = self.reg.write_json('reg/bindings-other.json', bindings)
        out = self.reg.root / 'early' / 'block'
        with self.assertRaisesRegex(ValueError, 'registered simulator digest'):
            self.reg.block('early', out)
        self.assertFalse(out.exists())

    def test_the_registration_comes_from_a_supplied_manifest_through_the_cli_and_is_hash_checked(self):
        # Why: the real registry names private documents; the published program takes it from the caller and refuses
        # any manifest or member input whose bytes differ, without editing module globals.
        path, digest = self.reg.registration_file()
        base = ['--registration', str(path), '--project', str(self.reg.root)]
        out = self.reg.root / 'cli-early'
        native = ['--showdown', str(PS), '--node', NODE]
        self.assertEqual(ps.main([*base, '--registration-sha256', digest, 'block', '--screen', 'early', '--pool', str(self.reg.pool),
                                  *native, '--out', str(out / 'block')]), 0)
        self.assertTrue((out / 'block/block.json').is_file())
        with self.assertRaisesRegex(ValueError, 'registration manifest differs'):
            ps.main([*base, '--registration-sha256', '0' * 64, 'block', '--screen', 'early', '--pool', str(self.reg.pool),
                     *native, '--out', str(self.reg.root / 'cli-refused-1')])
        draft = self.reg.root / self.reg.pins['draft'][0]
        original = draft.read_bytes();draft.write_bytes(original + b' ')
        with self.assertRaisesRegex(ValueError, 'differs from its bound hash'):
            ps.main([*base, '--registration-sha256', digest, 'block', '--screen', 'final', '--pool', str(self.reg.pool),
                     *native, '--out', str(self.reg.root / 'cli-refused-2')])
        draft.write_bytes(original)
        self.assertFalse((self.reg.root / 'cli-refused-1').exists() or (self.reg.root / 'cli-refused-2').exists())
        with self.assertRaisesRegex(ValueError, 'registration manifest is required'):
            ps.resolve(None)

    def test_the_published_program_carries_no_registry_of_private_documents(self):
        source = Path(ps.__file__).read_text()
        for private in ('tmp/flywheel', 'g3-progress-master', 'g3-data-binding', 'prereg-v4', 'g3-launch-plan', 'g3-reserve-balanced'):
            self.assertNotIn(private, source)

    def test_a_worker_or_metamon_tree_other_than_the_registered_harness_needs_a_recorded_decision(self):
        # The registered harness binds one worker and one Metamon tree; a screen on any other runtime must say so in
        # its own bindings and verdict rather than pass as the registered harness.
        exports = [self.reg.export(a, 'early') for a in ps.TRAINED]
        fixed = attempt.sha(self.reg.write_bytes('base/runtime/scripts/metamon-worker.py', b'fixed worker'))
        self.reg.write_json('base/runtime-manifest.json', {'scripts/x.py': H('x'), 'scripts/metamon-worker.py': fixed})
        deviation = {'worker': dict(registered=self.reg.worker, used=fixed)}
        with self.assertRaisesRegex(ValueError, 'registered harness bindings'):
            self.reg.configure('early', exports)
        wrong = self.reg.root / self.reg.write_json('deviation-wrong.json', dict(
            schema=ps.HARNESS_DEVIATION_SCHEMA, decision='recorded elsewhere', deviations={'metamonTree': deviation['worker']}))[0]
        with self.assertRaisesRegex(ValueError, 'registered harness bindings'):
            self.reg.configure('early', exports, deviation=wrong)
        record = self.reg.root / self.reg.write_json('deviation.json', dict(
            schema=ps.HARNESS_DEVIATION_SCHEMA, decision='recorded elsewhere', deviations=deviation))[0]
        early = self.reg.configure('early', exports, deviation=record)
        self.assertEqual(json.loads((early / 'screen.json').read_bytes())['harnessDeviations'], deviation)
        play(early, home_wins({'CLEAN', 'SELECTED'}))
        self.assertEqual(json.loads(ps.verdict(early, self.reg.root, self.reg.pins).read_bytes())['harnessDeviations'], deviation)

    def test_a_changed_export_after_configuration_refuses_the_run(self):
        exports = [self.reg.export(a, 'early') for a in ps.TRAINED]
        screen_dir = self.reg.configure('early', exports)
        ps.verify_screen(screen_dir, self.reg.root, self.reg.pins)
        path = Path(json.loads(exports[0].read_bytes())['export']['path'])
        path.write_bytes(path.read_bytes() + b'!')
        with self.assertRaisesRegex(ValueError, 'changed'):
            ps.run(screen_dir, project=self.reg.root, pins=self.reg.pins)


class DryRun(unittest.TestCase):
    """End to end on synthetic fixtures: export, block, configure, a simulated finished run with retained failures and
    censored games, terminal receipt, verdicts, and the final screen built from the early verdict."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = Registration(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_early_then_final_with_a_stopped_arm(self):
        early = self.reg.configure('early', [self.reg.export(a, 'early') for a in ps.TRAINED])
        screen = json.loads((early / 'screen.json').read_bytes())
        self.assertEqual((screen['arms'], screen['games'], screen['units']), (['H34', 'CLEAN', 'SELECTED'], 72, 3))
        cfg = json.loads((early / 'run/config.json').read_bytes())
        self.assertEqual((cfg['mode'], cfg['ledger'], cfg['identities']),
                         ('qualification', None, dict(sourceTreeSha256='tree', simulatorDigest=self.reg.simulator)))
        policies = {p['name']: p for p in json.loads((early / 'run/policies.json').read_bytes())}
        self.assertEqual(set(policies), {'H34', 'O34', 'CLEAN', 'SELECTED'})
        self.assertEqual((policies['H34'].get('pick'), policies['O34'].get('pick'), policies['CLEAN']['pick']), ('displayed', None, 'displayed'))
        with self.assertRaisesRegex(RuntimeError, 'NO_INTERIM_LOOK'):
            ps.verdict(early, self.reg.root, self.reg.pins)
        failing = {r['id'] for r in json.loads((early / 'run/slots.json').read_bytes()) if r['arm'] == 'CLEAN'}
        first = sorted(failing)[0]
        play(early, lambda r: 'failed' if r['id'] == first else home_wins({'CLEAN', 'H34'})(r))
        v = json.loads(ps.verdict(early, self.reg.root, self.reg.pins).read_bytes())
        self.assertEqual((v['validScreen'], v['nonCensoredMissingGames'], v['missingByArmAndState']), (True, 1, {'CLEAN:FAILED': 1}))
        self.assertEqual((v['arms']['clean']['status'], v['arms']['selected']['status']), ('CONTINUES', 'STOPPED_E1'))
        self.assertEqual((v['eligibleForFinal'], v['rule']), (['clean'], 'E1'))
        with self.assertRaises(FileExistsError):
            ps.verdict(early, self.reg.root, self.reg.pins)
        final_clean = self.reg.export('clean', 'final')
        with self.assertRaisesRegex(ValueError, 'early verdict'):
            self.reg.configure('final', [final_clean])
        with self.assertRaisesRegex(ValueError, 'not a playing arm'):
            self.reg.configure('final', [final_clean, self.reg.export('selected', 'final')], early / 'verdict.json')
        final = self.reg.configure('final', [final_clean], early / 'verdict.json')
        screen = json.loads((final / 'screen.json').read_bytes())
        self.assertEqual((screen['arms'], screen['games'], screen['excluded']),
                         (['H34', 'V1', 'CLEAN'], 144, {'selected': 'early verdict: STOPPED_E1'}))
        play(final, home_wins({'CLEAN'}))
        v = json.loads(ps.verdict(final, self.reg.root, self.reg.pins).read_bytes())
        self.assertEqual((v['passing'], v['challenger'], v['rule']), (['clean'], 'clean', 'F2'))
        self.assertEqual(v['contrasts']['clean']['v1']['exactMean'], '1')

    def test_the_screen_run_refuses_a_source_or_simulator_other_than_the_gated_one(self):
        # The preview gate proved the teams under one source tree and simulator; the qualification run must re-derive both
        # before its first unit, as a production run does.
        early = self.reg.configure('early', [self.reg.export(a, 'early') for a in ps.TRAINED])
        with unittest.mock.patch.object(attempt, 'require_cpu_only', lambda: None), \
                unittest.mock.patch.object(attempt, 'exclusive_jobs', lambda r: []), \
                unittest.mock.patch.object(attempt, 'integrity', lambda r: []), \
                unittest.mock.patch.object(attempt, 'execution_identities', lambda c: dict(sourceTreeSha256='tree', simulatorDigest='other')):
            with self.assertRaisesRegex(RuntimeError, 'preview-gated'):
                ps.run(early, project=self.reg.root, pins=self.reg.pins)
        self.assertFalse((early / 'run/units').exists())

    def test_both_arms_stopped_early_means_no_final_screen(self):
        early = self.reg.configure('early', [self.reg.export(a, 'early') for a in ps.TRAINED])
        play(early, home_wins({'H34'}))
        v = json.loads(ps.verdict(early, self.reg.root, self.reg.pins).read_bytes())
        self.assertEqual((v['rule'], v['generationStops'], v['finalScreen']), ('E2', True, False))
        with self.assertRaisesRegex(ValueError, 'No eligible arm'):
            self.reg.configure('final', [], early / 'verdict.json')

    def test_censoring_above_two_percent_invalidates_the_early_screen(self):
        early = self.reg.configure('early', [self.reg.export(a, 'early') for a in ps.TRAINED])
        play(early, lambda r: 'censored' if r['slot'] == 'r0-f0-p1' else home_wins({'CLEAN', 'SELECTED'})(r))
        v = json.loads(ps.verdict(early, self.reg.root, self.reg.pins).read_bytes())
        self.assertEqual((v['censoredGames'], v['validScreen'], v['eligibleForFinal'], v['finalScreen']), (3, False, [], False))

    def test_an_instrumentation_failure_drops_the_arm_from_the_early_screen(self):
        evidence = self.reg.root / self.reg.write_json('monitor-stop.json', dict(stop='nonfinite'))[0]
        early = self.reg.configure('early', [self.reg.export('clean', 'early')], failed={'selected': evidence})
        screen = json.loads((early / 'screen.json').read_bytes())
        self.assertEqual((screen['arms'], screen['games']), (['H34', 'CLEAN'], 48))
        play(early, home_wins({'CLEAN'}))
        v = json.loads(ps.verdict(early, self.reg.root, self.reg.pins).read_bytes())
        self.assertEqual((v['eligibleForFinal'], v['arms']['selected']['status']), (['clean'], 'INELIGIBLE'))


if __name__ == '__main__':
    unittest.main()
