"""Request-legal sidecars: the producer derives each decision's legal set from the native request record, refuses
rather than guesses, and the training loader masks actor and critic targets with exactly those sets.

Why it matters: collection masked each choice with the battle request's legal set, but the native training loader
admits every known move (maybe_valid_actions), so a Choice lock, a trap, Encore or an empty PP slot leaves actions in
the training mask that the player could not choose. The fixture battle below is synthetic: a hand-written private
protocol stream replayed through the pinned decoder, one decision per situation.

Opt-in parts (reported as skipped otherwise):
  UU_NATIVE_DATA_TESTS=1         native CPU training through generation_train on fixture trajectories;
  UU_LEGAL_SIDECAR_SAMPLE=DIR    a measured sample (DIR/sample.jsonl, DIR/decode.out.jsonl) whose legal sets the
                                 producer must reproduce exactly.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import gate_inputs

gate_inputs.require()

import lz4.frame
import metamon.rl  # noqa: F401  first, as in the trainer: it initializes the dex the decoder then shares
import numpy as np

import legal_sidecar as ls

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROOM = 'battle-gen9uu-fixture'
STAGE_BLOCK = 'production-0000'
TRAPPED = "[Unavailable choice] Can't switch: The active Pokémon is trapped"

TEAM = [  # name, gender, moves (ids), display names, item, ability, tera, hp
    ('Garchomp', 'M', ['earthquake', 'outrage', 'stoneedge', 'uturn'], ['Earthquake', 'Outrage', 'Stone Edge', 'U-turn'],
     'choicescarf', 'roughskin', 'Ground', 357),
    ('Blissey', 'F', ['calmmind', 'seismictoss', 'softboiled', 'stealthrock'], ['Calm Mind', 'Seismic Toss', 'Soft-Boiled', 'Stealth Rock'],
     'heavydutyboots', 'naturalcure', 'Fairy', 651),
    ('Clefable', 'F', ['calmmind', 'flamethrower', 'moonblast', 'softboiled'], ['Calm Mind', 'Flamethrower', 'Moonblast', 'Soft-Boiled'],
     'leftovers', 'magicguard', 'Water', 394),
    ('Skarmory', 'M', ['bodypress', 'roost', 'spikes', 'whirlwind'], ['Body Press', 'Roost', 'Spikes', 'Whirlwind'],
     'rockyhelmet', 'sturdy', 'Dragon', 334),
    ('Toxapex', 'F', ['haze', 'recover', 'surf', 'toxic'], ['Haze', 'Recover', 'Surf', 'Toxic'],
     'blacksludge', 'regenerator', 'Fairy', 303),
    ('Tyranitar', 'M', ['crunch', 'earthquake', 'stealthrock', 'stoneedge'], ['Crunch', 'Earthquake', 'Stealth Rock', 'Stone Edge'],
     'leftovers', 'sandstream', 'Ghost', 404),
]
FOES = ['Corviknight, M', 'Gothitelle, F', 'Hippowdon, M', 'Slowking, M', 'Gliscor, M', 'Rotom-Wash']

# Expected request-legal sets, by hand from the request (indices: moves 0-3 in alphabetical move order, switches 4-8
# in alphabetical species order of the healthy bench, Tera moves 9-12), and the native loader's looser set.
# Garchomp: earthquake 0, outrage 1, stoneedge 2, uturn 3. Bench: Blissey, Clefable, Skarmory, Toxapex, Tyranitar.
# Blissey (after Garchomp faints): calmmind 0, seismictoss 1, softboiled 2, stealthrock 3. Bench: four, 4-7.
ALL13 = list(range(13))
SITUATIONS = [  # (label, rqid, request-legal, native loose set, recorded action)
    ('ordinary', 2, ALL13, ALL13, 0),
    ('choice lock', 3, [0, 4, 5, 6, 7, 8, 9], ALL13, 0),
    ('trapped', 4, [0, 1, 2, 3, 9, 10, 11, 12], ALL13, 1),
    ('forced switch', 5, [4, 5, 6, 7, 8], [4, 5, 6, 7, 8], 4),
    ('encore', 6, [1, 4, 5, 6, 7, 10], [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12], 1),
    ('no pp', 7, [0, 1, 3, 4, 5, 6, 7, 9, 10, 12], [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12], 1),
    ('trapped retry', 8, [0, 1, 2, 3, 9, 10, 11, 12], [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12], 1),
]


def mon(index, active=False, fainted=False, pp=None):
    name, gender, moves, _, item, ability, tera, hp = TEAM[index]
    return {'ident': f'p1: {name}', 'details': f'{name}, {gender}', 'condition': '0 fnt' if fainted else f'{hp}/{hp}',
            'active': active, 'stats': {'atk': 200, 'def': 200, 'spa': 200, 'spd': 200, 'spe': 200}, 'moves': moves,
            'baseAbility': ability, 'item': item, 'pokeball': 'pokeball', 'ability': ability, 'commanding': False,
            'reviving': False, 'teraType': tera, 'terastallized': ''}


def side(active, fainted=()):
    order = [active] + [i for i in range(6) if i != active]
    return {'name': 'Offline p1', 'id': 'p1', 'pokemon': [mon(i, active=i == active, fainted=i in fainted) for i in order]}


def moves(index, enabled=None, pp=None):
    _, _, ids, names, *_ = TEAM[index]
    pp = pp or {}
    return [{'move': n, 'id': i, 'pp': pp.get(i, 16), 'maxpp': 16, 'target': 'normal',
             'disabled': (enabled is not None and i not in enabled) or pp.get(i, 16) == 0} for i, n in zip(ids, names)]


def request(rqid, **fields):
    return '|request|' + json.dumps({**fields, 'rqid': rqid})


def private_stream():
    """One synthetic p1 battle: one decision per situation, in the collector's chunk order."""
    header = ['|t:|1', '|gametype|singles', '|player|p1|Offline p1||', '|player|p2|Offline p2||', '|gen|9',
              '|tier|[Gen 9] UU', '|clearpoke'] + [f'|poke|p1|{n}, {g}|' for n, g, *_ in TEAM] + \
             [f'|poke|p2|{d}|' for d in FOES] + ['|teampreview']
    active = lambda index, **extra:[{'moves': moves(index, **{k: v for k, v in extra.items() if k in ('enabled', 'pp')}),
                                     **{k: v for k, v in extra.items() if k not in ('enabled', 'pp')}}]
    return ['|init|battle', '\n'.join(header),
            request(1, teamPreview=True, maxChosenTeamSize=6, side=side(0)),
            '|\n|t:|2\n|teamsize|p1|6\n|teamsize|p2|6\n|start\n|switch|p1a: Garchomp|Garchomp, M|357/357\n'
            '|switch|p2a: Corviknight|Corviknight, M|100/100\n|turn|1',
            request(2, active=active(0, canTerastallize='Ground'), side=side(0)),
            '|\n|t:|3\n|move|p1a: Garchomp|Earthquake|p2a: Corviknight\n|-immune|p2a: Corviknight\n|turn|2',
            request(3, active=active(0, enabled={'earthquake'}, canTerastallize='Ground'), side=side(0)),
            '|\n|t:|4\n|move|p1a: Garchomp|Earthquake|p2a: Corviknight\n|-immune|p2a: Corviknight\n'
            '|switch|p2a: Gothitelle|Gothitelle, F|100/100\n|turn|3',
            request(4, active=active(0, trapped=True, canTerastallize='Ground'), side=side(0)),
            '|\n|t:|5\n|move|p1a: Garchomp|Outrage|p2a: Gothitelle\n|-damage|p2a: Gothitelle|60/100\n'
            '|move|p2a: Gothitelle|Psychic|p1a: Garchomp\n|-damage|p1a: Garchomp|0 fnt\n|faint|p1a: Garchomp\n|upkeep',
            request(5, forceSwitch=[True], side=side(0, fainted={0})),
            '|\n|t:|6\n|switch|p1a: Blissey|Blissey, F|651/651\n|turn|4',
            request(6, active=active(1, enabled={'seismictoss'}, canTerastallize='Fairy'), side=side(1, fainted={0})),
            '|\n|t:|7\n|move|p1a: Blissey|Seismic Toss|p2a: Gothitelle\n|-damage|p2a: Gothitelle|30/100\n|turn|5',
            request(7, active=active(1, pp={'softboiled': 0}, canTerastallize='Fairy'), side=side(1, fainted={0})),
            '|\n|t:|8\n|move|p1a: Blissey|Seismic Toss|p2a: Gothitelle\n|-damage|p2a: Gothitelle|10/100\n|turn|6',
            request(8, active=active(1, maybeTrapped=True, canTerastallize='Fairy'), side=side(1, fainted={0})),
            f'|error|{TRAPPED}',
            request(8, active=active(1, trapped=True, canTerastallize='Fairy'), side=side(1, fainted={0})),
            '|\n|t:|9\n|move|p1a: Blissey|Seismic Toss|p2a: Gothitelle\n|-damage|p2a: Gothitelle|0 fnt\n'
            '|faint|p2a: Gothitelle\n|win|Offline p2']


def trajectory_rows():
    kind = {5: 'forced_switch'}
    row = lambda side_, rqid, kind_, accepted=True:{'side': side_, 'rqid': rqid, 'accepted': accepted,
        'identity': {'roomId': ROOM, 'rqid': rqid, 'requestKind': kind_}}
    rows = [row('p1', 1, 'team_preview'), row('p2', 1, 'team_preview'), row('p2', 2, 'move')]
    for _, rqid, *_ in SITUATIONS:
        if rqid == 8:rows.append(row('p1', 8, 'move', accepted=False))  # the rejected switch before the trapped retry
        rows.append(row('p1', rqid, kind.get(rqid, 'move')))
    return rows


def stored_states(stream):
    """The training states, as collection stores them: the decoder's state at each decision's last request."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / 'p1-private.jsonl';path.write_text(''.join(json.dumps(c) + '\n' for c in stream))
        snaps = ls.replay(path, 'p1', ROOM)
    states = [snaps[rqid][0] for _, rqid, *_ in SITUATIONS]
    final = dict(copy.deepcopy(states[-1]), battle_complete=True, battle_won=False, battle_lost=True, terminal_score=0.0)
    return states + [final]


def payload(states, actions):
    data = {'schema': 'uu-native-replay@2', 'states': states, 'actions': list(actions) + [-1], 'complete': True,
            'outcome': 'LOSS', 'terminal_score': 0.0}
    return lz4.frame.compress(json.dumps(data).encode())


class World:
    """A collection stage: server/<block>-manifest.json, the POV under server/piles, native records under worker-*."""

    def __init__(self, root):
        self.root = Path(root);self.stage = self.root / 'stage';self.stream = private_stream()
        self.states = stored_states(self.stream)
        server = self.stage / 'server';server.mkdir(parents=True)
        self.manifest = server / f'{STAGE_BLOCK}-manifest.json'
        self.manifest.write_text(json.dumps({'source_sha256': {ls.DECODER: ls.DECODER_SHA256}}))

    def game(self, gid, actions=None, states=None, stream=None, rows=None, workers=('worker-0',)):
        actions = [s[4] for s in SITUATIONS] if actions is None else actions
        pov = self.stage / f'server/piles/{STAGE_BLOCK}/learner/metamon/gen9uu/metamon-gen9uu-{gid}_Unrated_p1_vs_other_01-01-2026_LOSS.json.lz4'
        pov.parent.mkdir(parents=True, exist_ok=True)
        pov.write_bytes(payload(self.states if states is None else states, actions))
        for worker in workers:
            native = self.stage / worker / gid;native.mkdir(parents=True)
            (native / 'p1-private.jsonl').write_text(''.join(json.dumps(c) + '\n' for c in (stream or self.stream)))
            (native / 'trajectory.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in (rows or trajectory_rows())))
        return {'id': gid, 'side': 'p1', 'host': 'macbox', 'path': str(pov), 'relPath': str(pov.relative_to(self.root)),
                'sha256': hashlib.sha256(pov.read_bytes()).hexdigest(), 'stageManifest': {'path': str(self.manifest)}}

    def native(self, row, worker='worker-0'):
        return self.stage / worker / row['id']


class Producer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='legal-sidecar-');self.addCleanup(self.tmp.cleanup)
        self.world = World(self.tmp.name)

    def produce(self, row):
        return ls.produce(row['path'], self.world.native(row), 'p1', row['sha256'])

    def test_each_situation_gets_exactly_the_request_legal_set(self):
        from metamon.interface import UniversalAction, UniversalState
        row = self.world.game('g-0001');sidecar = self.produce(row)
        self.assertEqual(sidecar['schema'], ls.SCHEMA);self.assertEqual(sidecar['povSha256'], row['sha256'])
        self.assertEqual([d['rqid'] for d in sidecar['decisions']], [s[1] for s in SITUATIONS])
        for (label, rqid, legal, loose, chosen), decision, state in zip(SITUATIONS, sidecar['decisions'], self.world.states):
            with self.subTest(label):
                self.assertEqual(decision['legal'], legal)
                # The native loader's mask, for contrast: equal where the request removes nothing, wider otherwise.
                native = sorted(a.action_idx for a in UniversalAction.maybe_valid_actions(UniversalState.from_dict(state)))
                self.assertEqual(native, loose)
                self.assertIn(chosen, legal)
        self.assertEqual(ls.encode(sidecar), ls.encode(self.produce(row)))  # deterministic bytes

    def test_refusals_never_guess(self):
        w = self.world;good = trajectory_rows()
        cases = {
            'join-count': dict(rows=[r for r in good if not (r['side'] == 'p1' and r['rqid'] == 7)]),
            'duplicate-rqid': dict(rows=good + [good[-1]], actions=[s[4] for s in SITUATIONS] + [1],
                                   states=w.states[:-1] + [w.states[-2], w.states[-1]]),
            'state-mismatch': dict(states=[dict(w.states[0], forced_switch=True)] + w.states[1:]),
            'action-not-legal': dict(actions=[0, 2, 1, 4, 1, 1, 1]),  # Earthquake-locked Garchomp recorded Stone Edge
            'missing-request': dict(stream=[c for c in w.stream if not (c.startswith('|request|') and json.loads(c[9:])['rqid'] == 7)]),
        }
        for reason, change in cases.items():
            with self.subTest(reason):
                row = w.game(f'g-{reason}', **change)
                with self.assertRaises(ls.Refused) as caught:self.produce(row)
                self.assertEqual(caught.exception.reason, reason, str(caught.exception))
        row = w.game('g-sha')
        with self.assertRaises(ls.Refused) as caught:ls.produce(row['path'], w.native(row), 'p1', '0' * 64)
        self.assertEqual(caught.exception.reason, 'pov-sha')
        (w.native(row) / 'p1-private.jsonl').unlink()
        with self.assertRaises(ls.Refused) as caught:self.produce(row)
        self.assertEqual(caught.exception.reason, 'native-record')
        row = w.game('g-pin')
        with mock.patch.object(ls, 'DECODER_SHA256', '1' * 64), self.assertRaises(ls.Refused) as caught:self.produce(row)
        self.assertEqual(caught.exception.reason, 'decoder-pin')

    def test_batch_writes_only_joined_povs_and_fails_unless_all_join(self):
        w = self.world;out = Path(self.tmp.name) / 'sidecars'
        good = [w.game(f'g-{i:04d}', actions=[0, 0, i % 4, 4 + i % 5, 1, i % 2, i % 4]) for i in range(3)]
        rows = good + [w.game('g-dup', workers=('worker-0', 'worker-1')), w.game('g-bad', actions=[0, 3, 1, 4, 1, 1, 1])]
        missing = w.game('g-missing');shutil.rmtree(w.native(missing));rows.append(missing)
        other = dict(good[0], id='g-elsewhere', host='winbox');rows.append(other)
        sources = Path(self.tmp.name) / 'sources.jsonl';sources.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        summary = ls.batch(sources, 'macbox', out, workers=1)
        self.assertEqual((summary['povs'], summary['joined'], summary['refused'], summary['status']), (6, 3, 3, 'FAIL'))
        self.assertEqual(summary['refusedByReason'], {'action-not-legal': 1, 'native-record': 2})
        index = {r['id']: r for r in map(json.loads, (out / 'index.jsonl').read_text().splitlines())}
        for row in rows[:6]:
            target = out / (row['relPath'] + ls.SUFFIX)
            self.assertEqual(target.exists(), index[row['id']]['status'] == 'JOINED', row['id'])
        for row in good:
            content = (out / (row['relPath'] + ls.SUFFIX)).read_bytes()
            self.assertEqual(content, ls.encode(self.produce(row)))
            self.assertEqual(index[row['id']]['sidecarSha256'], hashlib.sha256(content).hexdigest())
        with self.assertRaisesRegex(ValueError, 'Summary exists'):ls.batch(sources, 'macbox', out, workers=1)
        # All joined: exit 0, and a rerun over existing identical sidecars is accepted.
        sources.write_text(''.join(json.dumps(r) + '\n' for r in good))
        (out / 'summary.json').unlink()
        self.assertEqual(ls.main(['batch', str(sources), '--host', 'macbox', '--out', str(out), '--workers', '2']), 0)
        sources.write_text(''.join(json.dumps(r) + '\n' for r in rows[:6]));(out / 'summary.json').unlink()
        self.assertEqual(ls.main(['batch', str(sources), '--host', 'macbox', '--out', str(out)]), 1)
        stale = out / (good[0]['relPath'] + ls.SUFFIX);stale.write_bytes(stale.read_bytes().replace(b'"rqid":2', b'"rqid":9'))
        (out / 'summary.json').unlink();sources.write_text(json.dumps(good[0]) + '\n')
        self.assertEqual(ls.batch(sources, 'macbox', out, workers=1)['refusedByReason'], {'error': 1})

    def test_stage_manifest_must_record_the_pinned_decoder(self):
        row = self.world.game('g-stage');self.world.manifest.write_text(json.dumps({'source_sha256': {ls.DECODER: 'f' * 64}}))
        with self.assertRaises(ls.Refused) as caught:ls.stage_decoder(row)
        self.assertEqual(caught.exception.reason, 'stage-decoder')


def native_dataset():
    from metamon.data.parsed_replay_dset import MetamonDataset
    from metamon.rl.pretrained import Kakuna
    model = Kakuna()  # the collection and initializer spaces (default 13-action space)
    dset = object.__new__(MetamonDataset)
    dset.observation_space, dset.action_space, dset.reward_function = model.observation_space, model.action_space, model.reward_function
    dset.max_seq_len = None
    return dset


def processed(dset, path):
    from metamon.rl.metamon_to_amago import MetamonAMAGODataset
    proc = object.__new__(MetamonAMAGODataset);proc.parsed_replay_dset = dset
    return proc._process_data(dset.load_filename(str(path)))


def loose_sidecar(path):
    from metamon.interface import UniversalAction, UniversalState
    data = json.loads(lz4.frame.decompress(Path(path).read_bytes()))
    legal = [sorted(a.action_idx for a in UniversalAction.maybe_valid_actions(UniversalState.from_dict(s))) for s in data['states'][:-1]]
    return {'schema': ls.SCHEMA, 'povSha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'decisions': [{'rqid': q, 'legal': l} for q, l in zip(range(2, 2 + len(legal)), legal)]}


def same(a, b):
    import torch
    if isinstance(a, torch.Tensor):return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):return isinstance(b, dict) and list(a) == list(b) and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):return type(a) == type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if hasattr(a, '__dataclass_fields__'):return type(a) == type(b) and all(same(getattr(a, f), getattr(b, f)) for f in a.__dataclass_fields__)
    return type(a) == type(b) and a == b


class Loader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='legal-loader-');cls.world = World(cls.tmp.name)
        cls.row = cls.world.game('g-0001');cls.path = Path(cls.row['path'])
        cls.request = ls.produce(cls.path, cls.world.native(cls.row), 'p1')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def sidecar(self, value):
        Path(str(self.path) + ls.SUFFIX).write_bytes(ls.encode(value) if isinstance(value, dict) else value)

    def loader(self):
        dset = native_dataset();dset.__class__ = ls.RequestLegalDataset
        return dset

    def test_sidecar_equal_to_native_mask_changes_nothing(self):
        """Same loader output and processed batch row as the native loader, whole and sliced (same RNG draws)."""
        self.sidecar(loose_sidecar(self.path))
        for seq in (None, 3):
            native, sidecar = native_dataset(), self.loader()
            native.max_seq_len = sidecar.max_seq_len = seq
            random.seed(7);a = native.load_filename(str(self.path));after_a = random.random()
            random.seed(7);b = sidecar.load_filename(str(self.path));after_b = random.random()
            self.assertTrue(same(a, b), seq);self.assertEqual(after_a, after_b)
            random.seed(7);ra = processed(native, self.path);random.seed(7);rb = processed(sidecar, self.path)
            self.assertTrue(same(ra, rb), seq)

    def test_every_decision_is_masked_with_its_request_legal_set(self):
        self.sidecar(self.request)
        mask = processed(self.loader(), self.path).obs['illegal_actions']
        self.assertEqual([sorted((~m).nonzero().flatten().tolist()) for m in mask[:-1]], [s[2] for s in SITUATIONS])
        self.assertTrue(bool(mask[-1].all()))  # the terminal row stays all-illegal (unmasked by the actor), as natively
        native = processed(native_dataset(), self.path).obs['illegal_actions']
        self.assertEqual([sorted((~m).nonzero().flatten().tolist()) for m in native[:-1]], [s[3] for s in SITUATIONS])

    def test_refuses_instead_of_falling_back(self):
        loader = self.loader()
        Path(str(self.path) + ls.SUFFIX).unlink(missing_ok=True)
        with self.assertRaisesRegex(ValueError, 'Missing request-legal sidecar'):loader.load_filename(str(self.path))
        self.sidecar(dict(self.request, povSha256='0' * 64))
        with self.assertRaisesRegex(ValueError, 'Sidecar is for another POV'):loader.load_filename(str(self.path))
        self.sidecar(dict(self.request, decisions=self.request['decisions'][:-1]))
        with self.assertRaisesRegex(ValueError, 'Sidecar has 6 decisions, trajectory 7'):loader.load_filename(str(self.path))
        illegal = copy.deepcopy(self.request);illegal['decisions'][1]['legal'] = [2, 4]  # recorded action 0 not in it
        self.sidecar(illegal)
        with self.assertRaisesRegex(ValueError, r'outside the request-legal set at decisions \[1\]'):loader.load_filename(str(self.path))
        for bad in [dict(self.request, schema='other'), dict(self.request, extra=1)]:
            self.sidecar(bad)
            with self.assertRaisesRegex(ValueError, 'Malformed sidecar'):loader.load_filename(str(self.path))
        broken = copy.deepcopy(self.request);broken['decisions'][0]['legal'] = [13]
        self.sidecar(broken)
        with self.assertRaisesRegex(ValueError, 'Malformed sidecar decision'):loader.load_filename(str(self.path))
        self.sidecar(self.request)
        loader.load_filename(str(self.path))  # and the intact sidecar loads

    def test_every_training_dataloader_reads_request_legal_datasets(self):
        """Binding swaps every native member; each DataLoader made afterwards (one per epoch) is checked as it is made,
        so no epoch can train on a native dataset or on a loader over anything but the bound dataset."""
        from types import SimpleNamespace
        import generation_data as gd
        member = lambda:SimpleNamespace(parsed_replay_dset=native_dataset(), _process_data=None)
        e = SimpleNamespace(dataset=SimpleNamespace(all_datasets=[member(), member()]))
        def init_dloaders():
            e.train_dloader = SimpleNamespace(dataset=e.dataset);return e.train_dloader
        e.init_dloaders = init_dloaders;init_dloaders()
        self.assertEqual(gd.bind_legal_masks(e), {'legalMask': gd.LEGAL_MASK, 'datasets': 2})
        self.assertEqual({type(m.parsed_replay_dset) for m in e.dataset.all_datasets}, {ls.RequestLegalDataset})
        e.init_dloaders()  # a later epoch over the bound dataset
        e.dataset.all_datasets.append(member())  # a native member appearing later
        with self.assertRaisesRegex(ValueError, 'would load with the native mask'):e.init_dloaders()
        e.dataset.all_datasets.pop()
        self.assertEqual(gd.verify_legal_loader(e), 2)
        e.train_dloader = SimpleNamespace(dataset=SimpleNamespace(all_datasets=[member()]))  # a loader over another dataset
        with self.assertRaisesRegex(ValueError, 'does not read the bound dataset'):gd.verify_legal_loader(e)


# ---------------------------------------------------------------- native CPU training through generation_train

STEPS = 4


def native_world(root):
    """Fixture trajectories (same requests, varied recorded actions) in two piles: one with sidecars equal to the native
    mask, one with the request-legal sidecars; plus the synthetic build pile the tiny checkpoint is made from."""
    import test_generation_monitor as tgm
    world = World(root / 'world');piles = {}
    for kind in ('loose', 'request'):
        pile = root / f'pile-{kind}/gen9uu';pile.mkdir(parents=True);piles[kind] = pile.parent
    for i in range(8):
        actions = [i % 13, 0, [0, 1, 2, 3, 9, 10, 11, 12][i % 8], 4 + i % 5, 1, [0, 1, 3][i % 3], [0, 1, 2, 3][i % 4]]
        row = world.game(f'g-{i:04d}', actions=actions)
        name = f'gen9uu-{100 + i // 2}_1500_alpha{i % 2}_vs_beta{i % 2}_01-01-2026_LOSS.json.lz4'
        for kind in piles:
            target = piles[kind] / 'gen9uu' / name;shutil.copyfile(row['path'], target)
            value = loose_sidecar(target) if kind == 'loose' else ls.produce(target, world.native(row), 'p1')
            Path(str(target) + ls.SUFFIX).write_bytes(ls.encode(value))
    build = root / 'build-pile/UUKakuna/metamon/gen9uu';build.mkdir(parents=True);(root / 'cache').mkdir()
    for i in range(4):(build / f'gen9uu-{100 + i}_1500_a_vs_b_01-01-2026_WIN.json.lz4').write_text(json.dumps(dict(seed=i, turns=6)))
    (root / 'tiny.gin').write_text(tgm.TINY_GIN.format(finetune=tgm.VENDOR / 'metamon/rl/configs/training/finetune.gin'))
    (root / 'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {build.parent}\n    weight: 1.0\n')
    for kind, pile in piles.items():
        (root / f'{kind}.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {pile}\n    weight: 1.0\n')
    base = dict(purpose='legal-mask-test', rewardFunction='AggressiveShapedReward')
    for name, identity in [('native', base), ('sidecar', dict(base, legalMask='request-legal-sidecar'))]:
        (root / f'identity-{name}.json').write_text(json.dumps(identity))


RUNS = {'native': ('identity-native.json', 'loose.yaml'), 'maybe': ('identity-sidecar.json', 'loose.yaml'),
        'request': ('identity-sidecar.json', 'request.yaml')}


def native_helper(run, fixture):
    """Subprocess body: one native generation_train process; records every batch and every actor/target-actor mask."""
    import torch
    import test_generation_monitor as tgm
    fixture = Path(fixture)
    if run == 'checkpoint':return tgm.helper('checkpoint', fixture, 'build')
    torch.set_num_threads(1)
    from metamon.rl.metamon_to_amago import MetamonAMAGOExperiment
    import generation_train
    record = {'batches': [], 'masks': {}, 'logitChecks': 0}
    native_step = MetamonAMAGOExperiment.train_step

    def watch(module, label):
        forward = module.actor_network_forward
        def checked(state, log_dict=None, straight_from_obs=None):
            out = forward(state, log_dict=log_dict, straight_from_obs=straight_from_obs)
            mask = straight_from_obs['illegal_actions'].bool();free = mask.all(-1, keepdim=True)
            effective = (mask & ~free).unsqueeze(2).expand_as(out)
            if not bool(torch.isneginf(out[effective]).all()) or not bool(torch.isfinite(out[~effective]).all()):
                raise AssertionError(f'{label} logits are not masked exactly by illegal_actions')
            record['logitChecks'] += 1
            rows = record['masks'].setdefault(label, set())
            for b in range(mask.shape[0]):
                rows.add(json.dumps([sorted((~m).nonzero().flatten().tolist()) for m in mask[b]]))
            return out
        module.actor_network_forward = checked

    def step(e, batch, log_step):
        if not record['batches']:
            watch(e.policy.actor, 'actor')
            if not e.policy.use_target_actor:raise AssertionError('Fixture expects the native target actor for critic draws')
            watch(e.policy.target_actor, 'targetActor')
        from generation_monitor import native_datasets
        record.setdefault('loaders', []).append([sorted({type(d.parsed_replay_dset).__name__ for d in native_datasets(e)}),
                                                 e.train_dloader.dataset is e.dataset])
        digest = lambda t:hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
        record['batches'].append({'illegal': digest(batch.obs['illegal_actions']), 'actions': digest(batch.actions),
                                  'rewards': digest(batch.rews), 'obs': {k: digest(v) for k, v in sorted(batch.obs.items())
                                                                        if k != 'illegal_actions'}})
        return native_step(e, batch, log_step)
    MetamonAMAGOExperiment.train_step = step
    identity, data = RUNS[run]
    sys.argv = ['generation_train', '--out', str(fixture / f'{run}-updates.jsonl'), '--identity', str(fixture / identity),
                '--seed', '2718', '--', '--run_name', 'run', '--save_dir', str(fixture / run), '--base_model', 'UUKakuna',
                '--base_checkpoint', '34', '--dataset_config', str(fixture / data), '--train_gin_config', str(fixture / 'tiny.gin'),
                '--reward_function', 'AggressiveShapedReward', '--epochs', '1', '--steps_per_epoch', str(STEPS),
                '--batch_size_per_gpu', '2', '--grad_accum', '1', '--ckpt_interval', '1', '--dloader_workers', '0',
                '--async_env_mp_context', 'spawn', '--eval_gens']
    generation_train.main()
    record['masks'] = {k: sorted(v) for k, v in record['masks'].items()}
    (fixture / f'{run}-record.json').write_text(json.dumps(record))


@unittest.skipUnless(os.environ.get('UU_NATIVE_DATA_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_DATA_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class NativeTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_generation_monitor as tgm
        cls.tmp = tempfile.TemporaryDirectory(prefix='legal-native-');cls.fixture = Path(cls.tmp.name)
        # The monitor tests' CPU environment, but on this process's Metamon (assembled with its data: the real loader
        # tokenizes real states, unlike the synthetic reader those tests use).
        native_world(cls.fixture)
        cls.env = dict(tgm.environment(cls.fixture), PYTHONPATH=os.pathsep.join([str(Path(metamon.__file__).parents[1]), str(HERE)]))
        cls.launch('checkpoint')
        cls.results = {run: cls.launch(run) for run in RUNS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def launch(cls, run):
        with (cls.fixture / f'{run}.log').open('w') as log:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--native-helper', run, str(cls.fixture)],
                                    cwd=ROOT, env=cls.env, stdout=subprocess.PIPE, stderr=log, text=True, timeout=3600)
        if result.returncode:raise AssertionError(f'{run} exited {result.returncode}: ' + (cls.fixture / f'{run}.log').read_text()[-3000:])
        return result

    def record(self, run):
        return json.loads((self.fixture / f'{run}-record.json').read_text())

    def updates(self, run):
        return [{k: v for k, v in json.loads(s).items() if k != 'wallSeconds'} for s in (self.fixture / f'{run}-updates.jsonl').read_text().splitlines()]

    def state(self, run):
        import torch
        root = self.fixture / run / 'run/ckpts'
        policy = torch.load(root / 'policy_weights/policy_epoch_0.pt', map_location='cpu', weights_only=True)
        states = {p.name: torch.load(p, map_location='cpu', weights_only=False) for p in sorted((root / 'training_states/run_epoch_0').iterdir())
                  if p.name.endswith(('.bin', '.pkl', '.pt'))}
        for value in states.values():  # each run binds its own identity file; nothing else may differ
            if isinstance(value, dict) and 'identity' in value:value.pop('identity')
        return policy, states

    def test_sidecar_equal_to_the_native_mask_trains_byte_identically(self):
        events = [json.loads(l) for l in self.results['maybe'].stdout.splitlines() if l.startswith('{')]
        self.assertIn({'event': 'legal_mask_bound', 'legalMask': 'request-legal-sidecar', 'datasets': 1}, events)
        native, maybe = self.record('native'), self.record('maybe')
        self.assertEqual(len(native['batches']), STEPS);self.assertEqual(native['batches'], maybe['batches'])
        self.assertEqual(self.updates('native'), self.updates('maybe'))
        self.assertTrue(same(self.state('native'), self.state('maybe')))

    def test_actor_and_critic_targets_use_the_request_legal_mask_on_every_decision(self):
        native, request = self.record('native'), self.record('request')
        # Same trajectories in the same order: everything but the mask is identical.
        for a, b in zip(native['batches'], request['batches']):
            self.assertEqual((a['actions'], a['rewards'], a['obs']), (b['actions'], b['rewards'], b['obs']))
            self.assertNotEqual(a['illegal'], b['illegal'])
        # Every trajectory is whole (7 decisions < max_seq_len), so each row's mask is the fixture's sequence; the
        # actor (actor loss, filter weights) and the target actor (the critic's next-state draws) both saw only it.
        expected = json.dumps([s[2] for s in SITUATIONS] + [[]])
        loose = json.dumps([s[3] for s in SITUATIONS] + [[]])
        self.assertEqual(request['masks'], {'actor': [expected], 'targetActor': [expected]})
        self.assertEqual(native['masks'], {'actor': [loose], 'targetActor': [loose]})
        self.assertGreaterEqual(request['logitChecks'], 2 * STEPS)
        self.assertEqual(request['loaders'], [[['RequestLegalDataset'], True]] * STEPS)
        self.assertEqual(native['loaders'], [[['MetamonDataset'], True]] * STEPS)  # older identity: native, unchanged
        self.assertNotEqual(self.updates('native'), self.updates('request'))


# ---------------------------------------------------------------- the measured sample (opt-in, local data)

SAMPLE = os.environ.get('UU_LEGAL_SIDECAR_SAMPLE')


@unittest.skipUnless(SAMPLE, 'Measured sample: set UU_LEGAL_SIDECAR_SAMPLE to a directory with sample.jsonl and '
                             'decode.out.jsonl (reported as skipped otherwise)')
class MeasuredSample(unittest.TestCase):
    def test_producer_reproduces_every_measured_legal_set(self):
        root = Path(SAMPLE);measured = {}
        for line in (root / 'decode.out.jsonl').read_text().splitlines():
            r = json.loads(line);measured[(r['id'], r['side'])] = r
        povs = decisions = 0
        for line in (root / 'sample.jsonl').read_text().splitlines():
            row = json.loads(line);ref = measured[(row['id'], row['side'])]
            self.assertEqual(ref['status'], 'OK')
            sidecar = ls.produce(row['path'], row['native'], row['side'], row['sha256'])
            self.assertEqual([(d['rqid'], d['legal']) for d in sidecar['decisions']],
                             [(d['rqid'], d['request']) for d in ref['decisions']], (row['id'], row['side']))
            povs += 1;decisions += len(sidecar['decisions'])
        self.assertEqual(povs, len(measured))
        print(json.dumps({'samplePOVs': povs, 'sampleDecisions': decisions}), file=sys.stderr)



class Placement(unittest.TestCase):
    """Why: the trainer reads each POV's sidecar from beside the frozen file. A freeze that links the wrong sidecar, or
    leaves some POVs without one, would stop training mid-run or (if the digest check were absent) mask with another
    game's legal sets; so placement refuses before linking anything."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);d = self.d = Path(self.temp.name)
        self.frozen, self.legal = d / 'frozen', d / 'legal';kept, rows = [], []
        for i, (host, pile) in enumerate((('a', 0), ('a', 1), ('b', 0), ('b', 1))):
            tag, seat = f't{i // 2}', f'p{1 + i % 2}'  # two battles, both seats
            name = f'metamon-gen9uu-{tag}_Unrated_{seat}_vs_other_01-01-2026_WIN.json.lz4'
            payload = f'pov {i}'.encode();rel = f'stage{i}/server/piles/blk/G0/metamon/gen9uu/{name}'
            pov = self.frozen / f'pile-{pile}/UUKakuna/metamon/gen9uu' / f'blk--{name}';pov.parent.mkdir(parents=True, exist_ok=True)
            pov.write_bytes(payload)
            staged = self.legal / host / rel;staged.parent.mkdir(parents=True, exist_ok=True)
            Path(str(staged) + ls.SUFFIX).write_bytes(ls.encode(dict(schema=ls.SCHEMA, povSha256=ls.sha256(payload),
                                                                     decisions=[dict(rqid=2, legal=[0, i])])))
            kept.append(dict(file=f'blk--{name}', sha256=ls.sha256(payload), sourcePile=pile, battle_tag=tag, player=seat))
            rows.append(dict(id=tag, side=seat, block='blk', host=host, relPath=rel))
        (self.frozen / 'manifest.json').write_text(json.dumps(dict(complete=True, trajectories=len(kept), kept=kept)))
        self.sources = d / 'sources.jsonl';self.sources.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        self.kept, self.rows = kept, rows

    def frozen_pov(self, k):
        return self.frozen / f"pile-{k['sourcePile']}/UUKakuna/metamon/gen9uu" / k['file']

    def placed(self):
        return sorted(p.name for p in self.frozen.rglob('*' + ls.SUFFIX))

    def test_every_kept_pov_gets_its_own_sidecar_where_the_loader_reads_it(self):
        result = ls.place(self.frozen, self.legal, self.sources, self.d / 'placement.json')
        self.assertEqual(result['povs'], 4)
        for k, row in zip(self.kept, self.rows):
            pov = self.frozen_pov(k)
            self.assertEqual(ls.read_sidecar(pov, pov.read_bytes()), [[0, self.kept.index(k)]])
            staged = Path(str(self.legal / row['host'] / row['relPath']) + ls.SUFFIX)
            self.assertEqual(Path(str(pov) + ls.SUFFIX).stat().st_ino, staged.stat().st_ino)
        recorded = json.loads((self.d / 'placement.json').read_bytes())
        self.assertEqual(recorded['frozenManifestSha256'], ls.sha256((self.frozen / 'manifest.json').read_bytes()))
        self.assertEqual([r['sidecarSha256'] for r in recorded['sidecars']],
                         [ls.sha256(Path(str(self.legal / r['host'] / r['relPath']) + ls.SUFFIX).read_bytes()) for r in self.rows])

    def test_refusals_link_nothing(self):
        def other_bytes():  # the sidecar was produced for different POV bytes
            staged = Path(str(self.legal / self.rows[2]['host'] / self.rows[2]['relPath']) + ls.SUFFIX)
            staged.write_bytes(ls.encode(dict(schema=ls.SCHEMA, povSha256='0' * 64, decisions=[dict(rqid=2, legal=[1])])))
        def missing():
            Path(str(self.legal / self.rows[3]['host'] / self.rows[3]['relPath']) + ls.SUFFIX).unlink()
        def frozen_changed():
            self.frozen_pov(self.kept[3]).write_bytes(b'changed')
        def twice():
            with self.sources.open('a') as f:f.write(json.dumps(dict(self.rows[0], host='c')) + '\n')
        def renamed():  # the source row's block does not give the frozen name
            self.sources.write_text(''.join(json.dumps(dict(r, block='other') if i == 1 else r) + '\n' for i, r in enumerate(self.rows)))
        def already_there():
            Path(str(self.frozen_pov(self.kept[3])) + ls.SUFFIX).write_text('{}')
        for name, (break_it, error) in dict(other_bytes=(other_bytes, 'another POV'), missing=(missing, 'Missing'),
                                            frozen_changed=(frozen_changed, 'differs from its manifest'),
                                            twice=(twice, 'twice'), renamed=(renamed, 'name differs'),
                                            already_there=(already_there, 'legal')).items():
            with self.subTest(name):
                self.setUp();break_it()
                with self.assertRaisesRegex((ValueError, FileExistsError), error):
                    ls.place(self.frozen, self.legal, self.sources, self.d / 'placement.json')
                self.assertEqual(self.placed(), [] if name != 'already_there' else [self.kept[3]['file'] + ls.SUFFIX])
                self.assertFalse((self.d / 'placement.json').exists())

if __name__ == '__main__':
    if sys.argv[1:2] == ['--native-helper']:native_helper(*sys.argv[2:])
    else:unittest.main()
