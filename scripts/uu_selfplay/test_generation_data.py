"""Family cap in sampler weights, family independence and the trainer binding, on synthetic fixtures.

The `check` CLI is the production entry point; the native class drives generation_train.main through
metamon's build_dataset and amago's MixtureOfDatasets (set UU_NATIVE_DATA_TESTS=1 in the metamon runtime).
"""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import unittest.mock

import lz4.frame

import generation_data as gd

HERE = Path(__file__).resolve().parent
SPECIES = ['Pikachu', 'Charizard', 'Blastoise', 'Venusaur', 'Snorlax', 'Gengar', 'Eevee', 'Vaporeon', 'Jolteon',
           'Flareon', 'Espeon', 'Umbreon', 'Mew', 'Dragonite', 'Metagross', 'Latias', 'Salamence', 'Scizor',
           'Garchomp', 'Lucario', 'Togekiss', 'Gyarados', 'Tyranitar', 'Skarmory', 'Blissey', 'Chansey',
           'Ferrothorn', 'Magnezone', 'Heatran', 'Clefable', 'Starmie', 'Alakazam', 'Machamp', 'Golem', 'Slowbro',
           'Lapras', 'Jirachi', 'Celebi', 'Suicune', 'Raikou', 'Entei', 'Swampert', 'Sceptile', 'Blaziken',
           'Gardevoir', 'Breloom', 'Milotic', 'Absol', 'Infernape', 'Empoleon', 'Torterra', 'Weavile', 'Mamoswine',
           'Hippowdon', 'Kingdra', 'Azumarill']
GROUPS = {'e34':'3/5', 'recent':'1/5', 'self':'1/5'}
STRATA = [(g, s) for g in GROUPS for s in ('p1', 'p2')]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def key(names):
    return '|'.join(sorted(names))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1));return sha(path.read_bytes())


class World:
    """Six disjoint collection rosters, one progress and two retired rosters, six stratum piles."""
    def __init__(self, root, battles=None, progress=None, retired=None, ambiguous=False):
        self.root = root
        self.collection = [key(SPECIES[6*i:6*i+6]) for i in range(6)]
        self.progress = [progress or key(SPECIES[36:42])]
        self.retired = retired or [key(SPECIES[42:48]), key(SPECIES[48:54])]
        families = [dict(sha256=sha(k.encode()), key=k, split=s) for s, ks in
                    (('train', self.collection+self.progress), ('dev', self.retired)) for k in ks]
        if ambiguous:  # a retired family whose roster equals collection family 0: form collapse
            families.append(dict(sha256=sha(b'collapsed'), key=self.collection[0], split='dev'))
        self.fam = {k:sha(k.encode()) for k in self.collection+self.progress+self.retired}
        self.pool_sha = write_json(root/'pool.json', dict(families=families))
        panel = dict(schema='uu-progress-panel@1', certification=False, poolManifestSha256=self.pool_sha,
                     collection=[dict(family=self.fam[k], key=k) for k in self.collection],
                     progress=[dict(family=self.fam[k], key=k) for k in self.progress],
                     excludedCertificationFamilies=[self.fam[k] for k in self.retired]+([sha(b'collapsed')] if ambiguous else []))
        self.panel_sha = write_json(root/'panel.json', panel)
        if battles is None:  # every stratum: family j learner vs family j+1, so each family is 1/6 of every pile
            battles = {s:[(j, (j+1) % 6) for j in range(6)] for s in STRATA}
        self.battles = battles
        out = root/'filtered';out.mkdir();(out/'producer.py').write_text('# retained producer\n')
        kept, slots, n = [], [], 0
        for pile, stratum in enumerate(STRATA):
            data = out/f'pile-{pile}/UUKakuna/metamon/gen9uu';data.mkdir(parents=True)
            for learner, opponent in battles.get(stratum, []):
                tag = f'g3d4-train-{n:06d}';n += 1
                seat = stratum[1];other = 'p2' if seat == 'p1' else 'p1'
                families = {seat:self.collection[learner], other:self.collection[opponent]}
                models = {seat:'learner', other:{'e34':'G0', 'recent':'recent', 'self':'learner'}[stratum[0]]}
                slots.append(dict(id=tag, families={p:self.fam[k] for p, k in families.items()}, models=models,
                                  policySeed=n, split='train', opponentGroup=stratum[0], learnerSeat=seat))
                for player in ('p1', 'p2'):
                    names = families[player].split('|')
                    state = dict(player_active_pokemon=dict(base_species=names[0].lower()),
                                 available_switches=[dict(base_species=s.lower()) for s in names[1:]])
                    payload = lz4.frame.compress(json.dumps(dict(states=[state])).encode())
                    name = f'{tag}-{player}.json.lz4';(data/name).write_bytes(payload)
                    kept.append(dict(block=f'block-{pile}', battle_tag=tag, file=name, sha256=sha(payload),
                                     player=player, family=self.fam[families[player]],
                                     opponent_family=self.fam[families[other if player == seat else seat]],
                                     sourcePile=pile, terminal_score=float(player == seat)))
        self.kept, self.slots, self.out = kept, slots, out
        self.write_manifest()
        self.slots_sha = write_json(root/'slots.json', slots)
        deny = dict(complete=True, reservedFromFutureTraining=True, trainingEligible=False, povs=2,
                    inputs=[dict(sha256='a'*64), dict(sha256='b'*64)], battles=[dict(battleTag='battle-gen9uu-1', povIndexes=[0, 1])])
        self.deny_sha = write_json(root/'deny.json', deny)
        self.sources = {}
        self.source('historical', dict(schema='uu-certification-historical-uses@1', excludedFamilies=sorted(self.fam.values())), 'disjoint')
        self.source('progress', None, 'disjoint-lineage', path='panel.json', reader='panel:progress')
        self.source('retired', None, 'disjoint', path='panel.json', reader='panel:excludedCertificationFamilies')
        self.source('a1Block', dict(families={'c'*64:'attempt1Manifest', self.fam[self.collection[0]]:'attempt1Exclusions'}),
                    'disjoint', reader='attempt1-reservations')
        self.source('a2Exclusions', dict(schema='cert-a2-supply-exclusions@1', families={f:'x' for f in self.fam.values()}),
                    'excludes-training', reader='exclusions')
        self.source('a2Block', dict(schema=gd.FAMILY_LIST_SCHEMA, complete=True, families=['d'*64]), 'disjoint', reader='family-list')

    def write_manifest(self):
        manifest = dict(complete=True, qualificationOnly=False, panelSha256=self.panel_sha,
                        producerSha256=sha((self.out/'producer.py').read_bytes()), trajectories=len(self.kept),
                        sources=[dict(pile=f'block-{i}', manifestSha256='e'*64) for i in range(len(STRATA))],
                        battles=len(self.kept)//2, kept=self.kept)
        self.manifest_sha = write_json(self.out/'manifest.json', manifest)

    def source(self, category, value, relation, path=None, reader=None):
        if value is not None:
            path = f'{category}.json';write_json(self.root/path, value)
        self.sources[category] = dict(category=category, path=path, sha256=sha((self.root/path).read_bytes()),
                                      reader=reader or category, relation=relation)

    def spec(self, **overrides):
        spec = dict(schema=gd.SPEC_SCHEMA, manifest=dict(path='filtered/manifest.json', sha256=self.manifest_sha),
                    panel=dict(path='panel.json', sha256=self.panel_sha), pool=dict(path='pool.json', sha256=self.pool_sha),
                    slots=dict(path='slots.json', sha256=self.slots_sha), denyIndex=dict(path='deny.json', sha256=self.deny_sha),
                    split='train', opponentGroups=GROUPS, learnerSeats=['p1', 'p2'], minimumBattles=36, minimumPOVs=72,
                    minimumBattlesPerStratum=6, familyCap=dict(maxSampledPOVShare='1/5', minEffectiveFamilies='6'),
                    exposure=dict(maxMeanPasses=4, effectiveBatch=4, stepsPerEpoch=1), forbidden=list(self.sources.values()))
        spec.update(overrides)
        write_json(self.root/'spec.json', spec)
        return self.root/'spec.json'


def run_check(spec, out):
    return subprocess.run([sys.executable, str(HERE/'generation_data.py'), 'check', str(spec), str(out)],
                          capture_output=True, text=True)


class CapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_production_check_binds_exact_mixture_seats_and_family_shares(self):
        world = World(self.root)
        run = run_check(world.spec(), self.root/'binding')
        self.assertEqual(run.returncode, 0, run.stderr)
        receipt = json.loads((self.root/'binding/receipt.json').read_text());m = receipt['mixture']
        self.assertEqual(m['groupSampledMass'], {'e34':'3/5', 'recent':'1/5', 'self':'1/5'})
        self.assertEqual(m['strata'], {f'{g}|{s}':6 for g, s in STRATA})
        self.assertEqual({v['sampledShare'] for v in m['families'].values()}, {'1/6'})
        self.assertEqual((m['familyCount'], m['effectiveFamilies'], m['battles'], m['povs']), (6, 6.0, 36, 72))
        self.assertEqual(m['exposure'], dict(updates=72, sampledPOVs=288, meanPasses=4.0, maxFileExpectedPasses=7.2))
        self.assertEqual(sum(c['povs'] for c in m['familyCells']), 72)
        self.assertEqual({d['weight'] for d in receipt['directories']}, {'3/10', '1/10'})
        # The emitted YAML is what metamon loads: per-directory weights in stratum order.
        from metamon.rl.dataset_config import load_dataset_config
        config = load_dataset_config(str(self.root/'binding/dataset.yaml'))
        self.assertEqual((config.replay_weight, config.self_play, config.prev_dataset, config.anneal_epochs), (0.0, None, None, None))
        self.assertEqual([(c.dir, c.weight) for c in config.custom_replays],
                         [(d['root'], float(Fraction(d['weight']))) for d in receipt['directories']])
        self.assertEqual([c.weight for c in config.custom_replays], [.3, .3, .1, .1, .1, .1])
        leakage = receipt['independence']
        self.assertEqual((leakage['observedRostersResolved'], leakage['trainingFamilies']), (72, 6))
        self.assertEqual({r['category'] for r in leakage['forbidden']}, set(world.sources))
        self.assertEqual(receipt['producerSha256'], gd.sha_file(HERE/'generation_data.py'))

    def test_mixture_strata_come_from_the_shared_stratum_rule(self):
        """strata_split.py places POVs with stratum_of before the freeze, so the sampler must group them by the same
        rule: the battle's slot, whose learner seat holds for both POVs, never a POV's own player."""
        world = World(self.root);spec, _, limits = gd.load_spec(world.spec());groups = limits['groups']
        path = (world.out/'manifest.json').resolve();manifest = json.loads(path.read_bytes());by_id = gd.slot_index(world.slots)
        for row in manifest['kept']:  # opponent POVs included
            slot = by_id[row['battle_tag']]
            self.assertEqual(gd.stratum_of(by_id, row['battle_tag'], 'train', groups), (slot['opponentGroup'], slot['learnerSeat']))
        with self.assertRaisesRegex(ValueError, 'no declared slot'):gd.stratum_of(by_id, 'g3d4-train-999999', 'train', groups)
        with self.assertRaisesRegex(ValueError, 'outside the declared split'):gd.stratum_of(by_id, world.slots[0]['id'], 'dev', groups)
        with self.assertRaisesRegex(ValueError, 'outside the declared split'):gd.stratum_of(by_id, world.slots[0]['id'], 'train', {'self':1})
        plan, _, _ = gd.mixture(spec, limits, path, manifest, world.slots)
        self.assertEqual({d['pile']:(d['opponentGroup'], d['learnerSeat']) for d in plan}, dict(enumerate(STRATA)))
        rule, flip = gd.stratum_of, {'p1':'p2', 'p2':'p1'}
        swapped = lambda *a: (rule(*a)[0], flip[rule(*a)[1]])
        with unittest.mock.patch.object(gd, 'stratum_of', swapped):  # mixture must take its strata from the helper
            plan, _, _ = gd.mixture(spec, limits, path, manifest, world.slots)
        self.assertEqual({d['pile']:(d['opponentGroup'], d['learnerSeat']) for d in plan}, {i:(g, flip[s]) for i, (g, s) in enumerate(STRATA)})

    def test_cap_is_enforced_on_sampler_weights_not_raw_counts(self):
        # Family 0 fills a small, heavily weighted pile: 13/66 of POVs but 4/15 of sampled POVs.
        battles = {s:[(j, (j+1) % 6) for j in range(6)] for s in STRATA}
        battles[('e34', 'p1')] = [(0, 1), (0, 2), (0, 3)]
        world = World(self.root, battles=battles)
        counts = Counter(r['family'] for r in world.kept)
        count_share = Fraction(max(counts.values()), len(world.kept))
        self.assertLess(count_share, Fraction(1, 4))
        spec = world.spec(minimumBattles=33, minimumPOVs=66, minimumBattlesPerStratum=3,
                          familyCap=dict(maxSampledPOVShare='1/4', minEffectiveFamilies='5'))
        run = run_check(spec, self.root/'binding')
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('exceed the cap 1/4; largest 0.266667', run.stderr)
        self.assertFalse((self.root/'binding').exists())

    def test_strata_seats_minima_and_concentration_fail_loudly(self):
        world = World(self.root)
        for overrides, message in [(dict(minimumBattles=37), '36 battles < 37'),
                                   (dict(minimumBattlesPerStratum=7), 'Strata below 7'),
                                   (dict(familyCap=dict(maxSampledPOVShare='1/5', minEffectiveFamilies='61/10')), 'Effective families 6.000'),
                                   (dict(opponentGroups={'e34':'3/5', 'recent':'1/5', 'self':'1/4'}), 'sum exactly to 1'),
                                   (dict(opponentGroups={'e34':.6, 'recent':.2, 'self':.2}), 'exact decimal')]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):gd.check(world.spec(**overrides), self.root/'out')
        with self.assertRaisesRegex(ValueError, 'exactly'):gd.load_spec(world.spec(extra=1))

    def test_directory_must_hold_one_whole_stratum_and_every_stratum_must_exist(self):
        world = World(self.root, battles={s:[(j, (j+1) % 6) for j in range(6)] for s in STRATA if s != ('self', 'p2')})
        with self.assertRaisesRegex(ValueError, r"Missing strata: \[\('self', 'p2'\)\]"):gd.check(world.spec(), self.root/'o1')
        world = World(Path(tempfile.mkdtemp(dir=self.root)))
        world.slots[0]['opponentGroup'] = 'recent';world.slots_sha = write_json(world.root/'slots.json', world.slots)
        with self.assertRaisesRegex(ValueError, 'mixes strata'):gd.check(world.spec(), world.root/'o2')
        world = World(Path(tempfile.mkdtemp(dir=self.root)))
        world.slots[0]['families']['p1'] = world.slots[0]['families']['p2']
        world.slots_sha = write_json(world.root/'slots.json', world.slots)
        with self.assertRaisesRegex(ValueError, 'disagrees with the declared slot'):gd.check(world.spec(), world.root/'o3')
        world = World(Path(tempfile.mkdtemp(dir=self.root)))
        world.kept.pop();world.write_manifest()
        with self.assertRaisesRegex(ValueError, 'share one sampler directory'):gd.check(world.spec(), world.root/'o4')


class IndependenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def fails(self, world, message, **overrides):
        with self.assertRaisesRegex(ValueError, message):gd.check(world.spec(**overrides), world.root/'binding')
        self.assertFalse((world.root/'binding').exists())

    def test_observed_payload_roster_must_resolve_to_the_manifest_family(self):
        world = World(self.root);row = world.kept[0]
        path = world.out/f'pile-{row["sourcePile"]}/UUKakuna/metamon/gen9uu'/row['file']
        names = world.collection[3].split('|')
        state = dict(player_active_pokemon=dict(base_species=names[0].lower()),
                     available_switches=[dict(base_species=s.lower()) for s in names[1:]])
        path.write_bytes(lz4.frame.compress(json.dumps(dict(states=[state])).encode()))
        row['sha256'] = sha(path.read_bytes());world.write_manifest()
        self.fails(world, 'Observed roster disagrees with the manifest family')

    def test_form_collapsed_roster_is_rejected_as_ambiguous(self):
        self.fails(World(self.root, ambiguous=True), 'Observed roster rejected: unknown_or_ambiguous_family')

    def test_deny_index_payload_and_battle_compose_with_preflight(self):
        world = World(self.root)
        deny = json.loads((world.root/'deny.json').read_text())
        deny['inputs'][0]['sha256'] = world.kept[5]['sha256'];world.deny_sha = write_json(world.root/'deny.json', deny)
        self.fails(world, 'Deny-index payload entered training')
        deny['inputs'][0]['sha256'] = 'a'*64;deny['battles'][0]['battleTag'] = world.kept[5]['battle_tag']
        world.deny_sha = write_json(world.root/'deny.json', deny)
        self.fails(world, 'Deny-index battle entered training')

    def test_every_forbidden_block_and_downstream_exclusion_is_enforced(self):
        world = World(self.root);training = world.fam[world.collection[2]]
        world.source('a1Block', dict(families={training:'attempt1Manifest'}), 'disjoint', reader='attempt1-reservations')
        self.fails(world, 'a1Block: 1 checked families intersect')
        world = World(Path(tempfile.mkdtemp(dir=self.root)))
        world.source('a2Block', dict(schema=gd.FAMILY_LIST_SCHEMA, complete=True, families=[training]), 'disjoint', reader='family-list')
        self.fails(world, 'a2Block: 1 checked families intersect')
        world = World(Path(tempfile.mkdtemp(dir=self.root)))
        listed = {f:'x' for f in world.fam.values() if f != training}
        world.source('a2Exclusions', dict(schema='cert-a2-supply-exclusions@1', families=listed), 'excludes-training', reader='exclusions')
        self.fails(world, 'a2Exclusions: 1 checked families not excluded downstream')
        # Lineage: a progress roster sharing five species with a training roster.
        near = key(world.collection[1].split('|')[:5]+['Weavile'])
        self.fails(World(Path(tempfile.mkdtemp(dir=self.root)), progress=near), 'progress: 6 checked/forbidden roster pairs share >= 5|share >= 5')

    def test_historical_registry_forbids_every_used_family_except_the_collection(self):
        world = World(self.root)
        source = world.sources['historical'];content = (world.root/source['path']).read_bytes()
        collection = {world.fam[k] for k in world.collection}
        families, _ = gd.read_families(source, content, collection)
        self.assertEqual(families, {world.fam[k] for k in world.progress+world.retired})


class TrainerBindingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name)
        self.world = World(self.root)
        self.assertEqual(run_check(self.world.spec(), self.root/'binding').returncode, 0)
        self.receipt = json.loads((self.root/'binding/receipt.json').read_text())

    def tearDown(self):
        self.tmp.cleanup()

    def live(self, scale=None, drop=False):
        """amago MixtureOfDatasets stand-in: (dataset, weight) with each dataset's resolved filenames."""
        entries = []
        for d in self.receipt['directories']:
            names = sorted(str(p) for p in (Path(d['root'])/'gen9uu').glob('*.lz4'))
            if drop and d is self.receipt['directories'][0]:names = names[1:]
            weight = float(Fraction(d['weight']))*(scale if scale and d is self.receipt['directories'][-1] else 1)
            entries.append((SimpleNamespace(parsed_replay_dset=SimpleNamespace(dset_root=d['root'], filenames=names)), weight))
        return SimpleNamespace(_available_datasets=entries)

    def test_live_sampler_matches_receipt_and_rechecks_after_weight_updates(self):
        manifest = self.world.out/'manifest.json'
        result = gd.verify_live_sampler(self.live(), self.receipt, manifest)
        self.assertAlmostEqual(result['liveMaxSampledPOVShare'], 1/6, places=12)
        self.assertAlmostEqual(result['liveEffectiveFamilies'], 6, places=9)
        with self.assertRaisesRegex(ValueError, 'weight differs'):gd.verify_live_sampler(self.live(scale=3), self.receipt, manifest)
        with self.assertRaisesRegex(ValueError, 'files differ'):gd.verify_live_sampler(self.live(drop=True), self.receipt, manifest)
        dataset = self.live()
        def update(epoch):dataset._available_datasets[0] = (dataset._available_datasets[0][0], 5.)
        dataset.update_dset_weights = update
        gd.install_live_check(SimpleNamespace(dataset=dataset), self.receipt, manifest)
        with self.assertRaisesRegex(ValueError, 'weight differs'):dataset.update_dset_weights(1)

    def test_loader_and_dataset_yaml_must_be_the_bound_ones(self):
        membership = dict(manifestSha256=self.receipt['manifestSha256'],
                          resolvedFiles={d['root']:d['files'] for d in self.receipt['directories']})
        yaml = self.receipt['datasetConfig']['path']
        gd.bind_loader(self.receipt, membership, ['--dataset_config', yaml])
        with self.assertRaisesRegex(ValueError, 'resolved files'):
            gd.bind_loader(self.receipt, {**membership, 'resolvedFiles':{}}, ['--dataset_config', yaml])
        other = self.root/'other.yaml';other.write_text(Path(yaml).read_text().replace('0.3', '0.31', 1))
        with self.assertRaisesRegex(ValueError, 'dataset config differs'):gd.bind_loader(self.receipt, membership, ['--dataset_config', str(other)])
        with self.assertRaisesRegex(ValueError, 'differs from the frozen identity'):gd.load_receipt(self.root/'binding/receipt.json', '0'*64)


class ProgressFamilyTests(unittest.TestCase):
    def test_lineage_clean_retired_families_are_split_by_salt_and_shortfall_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            retired = [key(SPECIES[42:48]), key(SPECIES[48:54]), key(SPECIES[0:5]+['Kingdra']),
                       key(SPECIES[30:33]+SPECIES[50:53]), key(['Azumarill', 'Weavile', 'Mamoswine', 'Hippowdon', 'Kingdra', 'Celebi']),
                       key(SPECIES[0:3]+SPECIES[6:9]), key(SPECIES[12:15]+SPECIES[18:21]), key(SPECIES[24:27]+SPECIES[36:39])]
            world = World(root, retired=retired)
            held = []
            def hold(*keys):
                digest = write_json(root/'heldout.json', dict(schema='uu-paired-slot@1', split='held-out',
                                    families=[dict(family=world.fam[k], key=k) for k in keys]))
                held[:] = [dict(category='e3HeldOut', path='heldout.json', sha256=digest)]
            def spec(screens, forbidden):
                return write_json(root/'pspec.json', dict(schema=gd.PROGRESS_SPEC_SCHEMA, panel=dict(path='panel.json', sha256=world.panel_sha),
                    pool=dict(path='pool.json', sha256=world.pool_sha), candidates='panel:excludedCertificationFamilies',
                    salt='test-salt', screens=screens, forbidden=forbidden, heldOut=held))
            sources = [dict(world.sources['progress'], relation='disjoint-lineage'),
                       world.sources['a2Exclusions'], world.sources['a2Block']]
            hold(retired[7])
            spec({'final':3, 'early':3}, sources)
            result = gd.progress_families(root/'pspec.json')
            # Retired roster 2 shares five species with collection roster 0 and is never offered; the held-out
            # roster 7 is retired and lineage-clean but is never a selection family.
            self.assertEqual((result['heldOutExcluded'], result['candidates'], result['lineageNearDuplicatesOfTraining'],
                              result['lineageClean']), (1, 7, 1, 6))
            chosen = [r['family'] for screen in result['screens'].values() for r in screen]
            self.assertNotIn(world.fam[retired[2]], chosen)
            self.assertNotIn(world.fam[retired[7]], chosen)
            expected = sorted((world.fam[k] for k in retired[:7] if k != retired[2]), key=lambda h:sha(f'test-salt:{h}'.encode()))
            self.assertEqual(chosen, expected)
            spec({'final':4, 'early':3}, sources)
            with self.assertRaisesRegex(ValueError, 'Only 6 lineage-clean progress families; screens need 7'):gd.progress_families(root/'pspec.json')
            # Every held-out family must stay listed by every downstream exclusion.
            world.source('a2Narrow', dict(schema='cert-a2-supply-exclusions@1', families=[world.fam[k] for k in retired[:7]]),
                         'excludes-training', reader='exclusions')
            spec({'final':3, 'early':3}, sources+[world.sources['a2Narrow']])
            with self.assertRaisesRegex(ValueError, 'a2Narrow: 1 held-out families not excluded downstream'):gd.progress_families(root/'pspec.json')
            # Held-out specs are required, and must be held-out paired-slot specs.
            held[:] = []
            spec({'final':3, 'early':3}, sources)
            with self.assertRaisesRegex(ValueError, 'Held-out specs required'):gd.progress_families(root/'pspec.json')
            digest = write_json(root/'heldout.json', dict(schema='uu-paired-slot@1', split='dev', families=[dict(family=world.fam[retired[7]], key=retired[7])]))
            held[:] = [dict(category='e3HeldOut', path='heldout.json', sha256=digest)]
            spec({'final':3, 'early':3}, sources)
            with self.assertRaisesRegex(ValueError, 'e3HeldOut: held-out paired-slot spec required'):gd.progress_families(root/'pspec.json')
            hold(retired[7])
            block = dict(schema=gd.FAMILY_LIST_SCHEMA, complete=True, families=[world.fam[retired[0]]])
            world.source('a2Block', block, 'disjoint', reader='family-list')
            spec({'final':3, 'early':3}, [world.sources['a2Block'], world.sources['a2Exclusions']])
            with self.assertRaisesRegex(ValueError, 'a2Block: 1 checked families intersect'):gd.progress_families(root/'pspec.json')

    def test_written_result_binds_the_digests_of_the_spec_and_every_source_it_read(self):
        """A verifier recomputes every digest from the files on disk, independently of the producer. The spec is
        read before the downstream exclusions, so a spec digest taken from a later read would name an exclusion."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            retired = [key(SPECIES[42:48]), key(SPECIES[48:54]), key(SPECIES[0:3]+SPECIES[6:9]),
                       key(SPECIES[12:15]+SPECIES[18:21]), key(SPECIES[24:27]+SPECIES[36:39])]
            world = World(root, retired=retired)
            held = write_json(root/'heldout.json', dict(schema='uu-paired-slot@1', split='held-out',
                              families=[dict(family=world.fam[retired[4]], key=retired[4])]))
            sources = [dict(world.sources['progress'], relation='disjoint-lineage'), world.sources['a2Exclusions']]
            self.assertEqual([s['relation'] for s in sources].count('excludes-training'), 1)
            write_json(root/'pspec.json', dict(schema=gd.PROGRESS_SPEC_SCHEMA, panel=dict(path='panel.json', sha256=world.panel_sha),
                pool=dict(path='pool.json', sha256=world.pool_sha), candidates='panel:excludedCertificationFamilies', salt='test-salt',
                screens={'final':3}, forbidden=sources, heldOut=[dict(category='e3HeldOut', path='heldout.json', sha256=held)]))
            gd.main(['progress-families', str(root/'pspec.json'), str(root/'families.json')])
            written = json.loads((root/'families.json').read_bytes())
            spec = json.loads((root/'pspec.json').read_bytes())
            self.assertEqual(written['spec'], {'path':str((root/'pspec.json').resolve()), 'sha256':sha((root/'pspec.json').read_bytes())})
            self.assertNotIn(written['spec']['sha256'], {sha((root/s['path']).read_bytes()) for s in sources})
            self.assertEqual(written['producerSha256'], sha(Path(gd.__file__).read_bytes()))
            for bound in (spec['panel'], spec['pool'], *spec['heldOut']):
                self.assertEqual(sha((root/bound['path']).read_bytes()), bound['sha256'])
            self.assertEqual([(row['category'], row['sha256']) for row in written['forbidden']],
                             [(s['category'], sha((root/s['path']).read_bytes())) for s in sources])


# ---------------------------------------------------------------------------
# Native production entry point: generation_train -> metamon build_dataset -> amago MixtureOfDatasets.

def native_fixture(root):
    """Synthetic stratum piles for the native loader, the binding receipt and a frozen identity."""
    import test_generation_monitor as tgm
    rows, battles = [], {s:[(j, (j+1) % 6) for j in range(6)] for s in STRATA}
    world = World(root, battles=battles)
    import legal_sidecar
    for i, row in enumerate(world.kept):  # native synthetic reader: deterministic trajectory per file
        path = world.out/f'pile-{row["sourcePile"]}/UUKakuna/metamon/gen9uu'/row['file']
        path.write_text(json.dumps(dict(seed=i, turns=6 + i % 5)))
        # A data-bound identity trains only through request-legal sidecars (every action offered, here).
        Path(str(path)+legal_sidecar.SUFFIX).write_bytes(legal_sidecar.encode(dict(
            schema=legal_sidecar.SCHEMA, povSha256=sha(path.read_bytes()),
            decisions=[dict(rqid=t+2, legal=list(range(13))) for t in range(6 + i % 5)])))
    spec_path = world.spec();spec, spec_sha, limits = gd.load_spec(spec_path)
    manifest = json.loads((world.out/'manifest.json').read_bytes())
    plan, cells = gd.sampler_plan(spec, limits, (world.out/'manifest.json').resolve(), manifest, world.slots)
    receipt = gd.write_binding(root/'binding', spec_path, spec_sha, spec, plan, cells,
                               {'fixture':'synthetic native payloads; independence covered by IndependenceTests'})
    verified = {d['root']:d['files'] for d in receipt['directories']}
    identity = dict(purpose='data-binding-test', rewardFunction='AggressiveShapedReward', dataProof=dict(manifestSha256=world.manifest_sha, verifiedPOVs=verified),
                    dataBinding=dict(receiptSha256=gd.sha_file(root/'binding/receipt.json')), legalMask=gd.LEGAL_MASK)
    write_json(root/'identity.json', identity)
    pile = root/'build-pile/UUKakuna/metamon/gen9uu';pile.mkdir(parents=True)
    for i in range(4):(pile/f'gen9uu-{100+i}_1500_a_vs_b_01-01-2026_WIN.json.lz4').write_text(json.dumps(dict(seed=i, turns=6)))
    (root/'cache').mkdir()
    (root/'tiny.gin').write_text(tgm.TINY_GIN.format(finetune=tgm.VENDOR/'metamon/rl/configs/training/finetune.gin'))
    (root/'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {pile.parent}\n    weight: 1.0\n')
    return receipt


def native_helper(mode, fixture):
    import test_generation_monitor as tgm
    fixture = Path(fixture)
    if mode == 'checkpoint':return tgm.helper('checkpoint', fixture, 'build')
    import torch;torch.set_num_threads(1);tgm.synthetic_loader()
    from metamon.data.parsed_replay_dset import MetamonDataset
    synthetic = MetamonDataset.load_filename
    def recorded(self, filename):  # the request-legal loader refuses unrecorded actions; record every one
        obs, infos, rewards, dones = synthetic(self, filename)
        infos['chosen'] = [max(c, 0) for c in infos['chosen']];infos['missing'] = [False]*len(infos['missing'])
        return obs, infos, rewards, dones
    MetamonDataset.load_filename = recorded
    if mode == 'drift':  # a mixture whose live weights differ from the bound YAML after native configuration
        import amago.loading
        native = amago.loading.MixtureOfDatasets.update_dset_weights
        def drifted(self, epoch):
            native(self, epoch)
            self._available_datasets[0] = (self._available_datasets[0][0], self._available_datasets[0][1]*2)
        amago.loading.MixtureOfDatasets.update_dset_weights = drifted
    import generation_train
    receipt = json.loads((fixture/'binding/receipt.json').read_text())
    sys.argv = ['generation_train', '--out', str(fixture/f'{mode}-updates.jsonl'), '--identity', str(fixture/'identity.json'),
                '--seed', '2718', '--data-manifest', str(fixture/'filtered/manifest.json'),
                '--data-binding', str(fixture/'binding/receipt.json'), '--',
                '--run_name', 'run', '--save_dir', str(fixture/mode), '--base_model', 'UUKakuna', '--base_checkpoint', '34',
                '--dataset_config', receipt['datasetConfig']['path'], '--train_gin_config', str(fixture/'tiny.gin'),
                '--reward_function', 'AggressiveShapedReward', '--epochs', '1', '--steps_per_epoch', '2',
                '--batch_size_per_gpu', '2', '--grad_accum', '1', '--ckpt_interval', '1', '--dloader_workers', '0',
                '--async_env_mp_context', 'spawn', '--eval_gens']
    generation_train.main()


@unittest.skipUnless(os.environ.get('UU_NATIVE_DATA_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_DATA_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class NativeTrainerBinding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_generation_monitor as tgm
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-data-native-');cls.fixture = Path(cls.tmp.name)
        cls.receipt = native_fixture(cls.fixture);cls.env = tgm.environment(cls.fixture)
        cls.launch('checkpoint', check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def launch(cls, mode, check=False):
        with (cls.fixture/f'{mode}.log').open('w') as log:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--native-helper', mode, str(cls.fixture)],
                                    cwd=HERE.parents[1], env=cls.env, stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
        if check and result.returncode:
            raise AssertionError(f'{mode} exited {result.returncode}: '+(cls.fixture/f'{mode}.log').read_text()[-3000:])
        return result

    def events(self, result, name):
        return [json.loads(l) for l in result.stdout.splitlines() if l.startswith('{') and json.loads(l).get('event') == name]

    def test_live_native_mixture_is_the_bound_sampler_and_trains(self):
        result = self.launch('bound', check=True)
        [bound] = self.events(result, 'live_sampler_bound')
        self.assertEqual(bound['directories'], 6)
        # The live loader computes exactly the identity's reward, in every bound directory.
        self.assertEqual(self.events(result, 'reward_bound'), [dict(event='reward_bound', rewardFunction='AggressiveShapedReward', datasets=6)])
        self.assertAlmostEqual(bound['liveMaxSampledPOVShare'], self.receipt['mixture']['maxSampledPOVShare'], places=12)
        self.assertAlmostEqual(bound['liveEffectiveFamilies'], self.receipt['mixture']['effectiveFamilies'], places=9)
        self.assertEqual(len((self.fixture/'bound-updates.jsonl').read_text().splitlines()), 2)
        self.assertEqual(self.events(result, 'legal_mask_bound'), [dict(event='legal_mask_bound', legalMask=gd.LEGAL_MASK, datasets=6)])

    def test_drifted_native_weights_stop_before_any_update(self):
        result = self.launch('drift')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Live sampler weight differs from the data binding', (self.fixture/'drift.log').read_text())
        self.assertFalse((self.fixture/'drift-updates.jsonl').exists())


if __name__ == '__main__':
    if sys.argv[1:2] == ['--native-helper']:native_helper(*sys.argv[2:])
    else:unittest.main()
