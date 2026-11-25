"""Loader-vs-worker rl2 parity: the G3 training loader feeds a policy the reward history the advisor worker feeds it.

Generation training uses AggressiveShapedReward, the reward the live worker puts into rl2
(scripts/metamon-worker.py KakunaPolicy.propose). Two native processes, each on its own Metamon tree:

- worker: the pinned worker module (metamon_port.common.worker_module) on the live tree (tree hash ==
  source-pins.json metamon.tree_sha256). Its unmodified propose/commit compute the reward, the Timestep and rl2.
  Only the Battle-dependent edges are replaced: from_Battle returns the stored state (minus the G3-only outcome
  fields the live tree never produces), the legal set is the recorded action, the order/choice map is a fixed
  bijection, and the network is a stub that records the rl2s it is given.
- loader: the committed fork (vendor/metamon code + its listed data files, nothing else) through the trainer's
  own path: the dataset YAML generation_data writes, metamon build_dataset with the class the trainer's
  --reward_function names, generation_train.bind_reward, and generation_monitor.native_processor
  (MetamonAMAGODataset._process_data -> amago RLData.rl2s).

Every decision of every POV must agree on the whole rl2 vector (reward, previous-action one-hot).
The native class needs UU_REWARD_PARITY_WORKER_SOURCE and UU_REWARD_PARITY_LOADER_SOURCE (directories holding
metamon/) in the metamon runtime; without them it is reported as skipped.
`python test_reward_parity.py --compare DIR OUT [REWARD]` runs the same comparison on DIR/gen9uu/*.json.lz4.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VENDOR = ROOT/'vendor/metamon'
TOLERANCE = 1e-6
G3_ONLY_FIELDS = {'player_remaining', 'battle_complete', 'terminal_score'}  # outcome provenance; not in the live tree
WORKER_SOURCE = os.environ.get('UU_REWARD_PARITY_WORKER_SOURCE')
LOADER_SOURCE = os.environ.get('UU_REWARD_PARITY_LOADER_SOURCE')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_replay(path):
    import lz4.frame
    with lz4.frame.open(path, 'rb') as f:return json.loads(f.read())


def assemble():
    import importlib.util
    spec = importlib.util.spec_from_file_location('reward_parity_assemble', VENDOR/'assemble.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- native helpers (one process per tree)

def worker_helper(out, files):
    """rl2 rows the pinned worker's propose feeds the network, decision by decision."""
    import contextlib, dataclasses
    import metamon
    a = assemble()
    tree, _ = a.tree(Path(metamon.__file__).resolve().parents[1])
    if tree != json.loads((HERE/'source-pins.json').read_text())['metamon']['tree_sha256']:
        raise ValueError(f'Worker tree {tree} is not the live pin')
    sys.path.insert(0, str(ROOT/'scripts/metamon_port'))
    import common
    worker = common.worker_module()
    import numpy as np
    import torch
    from metamon.interface import UniversalAction, UniversalState
    from metamon.rl.metamon_to_amago import make_placeholder_env
    from metamon.rl.pretrained import Kakuna
    model = Kakuna()
    fields = {f.name for f in dataclasses.fields(UniversalState)}
    # A fixed bijection agent index -> valid official choice: moves 0-3, switches 4-8, tera moves 9-12.
    choice = {i:(dict(kind='move', moveSlot=i+1, terastallize=False) if i < 4 else dict(kind='switch', switchSlot=i-2)
                 if i < 9 else dict(kind='move', moveSlot=i-8, terastallize=True)) for i in range(13)}
    rows, expected = [], [None]

    class Network:
        def get_actions(self, obs, rl2s, time_idxs, sample, hidden_state):
            rows.append(dict(rl2=rl2s[0, 0].tolist(), time=int(time_idxs.reshape(-1)[0])))
            return torch.tensor([[expected[0]]]), hidden_state

    def live_state(stored):
        extra = set(stored)-fields
        if extra-G3_ONLY_FIELDS or fields-set(stored):raise ValueError(f'Stored state fields differ: {sorted(extra^(fields-set(stored)))}')
        return UniversalState.from_dict({k:copy.deepcopy(v) for k, v in stored.items() if k in fields})

    result = {'rewardFunction':type(model.reward_function).__name__, 'tree':tree, 'workerSha256':common.WORKER_SHA, 'files':{}}
    with mock.patch.object(UniversalState, 'from_Battle', staticmethod(lambda battle:battle.state)), \
         mock.patch.object(UniversalAction, 'definitely_valid_actions', staticmethod(lambda state, battle:[UniversalAction(battle.action)])), \
         mock.patch.object(UniversalAction, 'to_BattleOrder', lambda self, battle:self.action_idx), \
         mock.patch.object(worker, 'structural_choice', lambda order, request:dict(choice[order])):
        for path in files:
            body = read_replay(path);rows.clear()
            p = worker.KakunaPolicy.__new__(worker.KakunaPolicy)
            p.model, p.policy, p.hidden = model, Network(), None
            p.experiment = SimpleNamespace(DEVICE=torch.device('cpu'), caster=contextlib.nullcontext)
            p.wrapper = make_placeholder_env(model.observation_space, model.action_space)
            model.observation_space.reset()
            p.previous_state, p.step, p.pending = None, 0, None
            p.previous_action = np.zeros((1, p.wrapper.action_size), dtype=p.wrapper.action_dtype)
            for state, action in zip(body['states'][:-1], body['actions'][:-1]):
                state = live_state(state)
                expected[0] = model.action_space.action_to_agent_output(state, UniversalAction(action))
                p.commit(p.propose(SimpleNamespace(state=state, action=action), {}))
            result['files'][str(path)] = [dict(r) for r in rows]
    Path(out).write_text(json.dumps(result))


def loader_helper(out, root, reward, files):
    """rl2s the training loader builds for each stored trajectory, with the trainer's reward class."""
    from fractions import Fraction
    import metamon
    import generation_data, generation_monitor, generation_train
    a = assemble()
    tree = Path(metamon.__file__).resolve().parents[1]
    code, data = a.files(VENDOR), a.data()
    present = a.files(tree)
    if set(present) != set(code)|set(data) or any(sha(present[r]) != sha(code[r]) for r in code):
        raise ValueError('Loader tree is not the committed fork plus its data files')
    from metamon.interface import get_reward_function
    from metamon.rl.dataset_config import build_dataset, load_dataset_config
    from metamon.rl.pretrained import get_pretrained_model
    pretrained = get_pretrained_model('UUKakuna')
    with tempfile.TemporaryDirectory() as scratch:
        config = Path(scratch)/'dataset.yaml'
        config.write_bytes(generation_data.dataset_yaml([dict(root=str(Path(root).resolve()), weight=Fraction(1))]))
        dataset = build_dataset(load_dataset_config(str(config)), pretrained.observation_space, pretrained.action_space,
                                get_reward_function(reward), verbose=False)
    experiment = SimpleNamespace(dataset=dataset)
    bound = generation_train.bind_reward(experiment, reward)
    process = generation_monitor.native_processor(experiment)
    result = {'bound':bound, 'tree':a.tree(tree)[0], 'defaultReward':type(pretrained.reward_function).__name__, 'files':{}}
    for path in files:
        result['files'][str(path)] = process(str(Path(path).resolve())).rl2s.tolist()
    Path(out).write_text(json.dumps(result))


def environment(source, scratch):
    return dict(os.environ, PYTHONPATH=f'{source}{os.pathsep}{HERE}', CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TORCHDYNAMO_DISABLE='1',
                METAMON_CACHE_DIR=str(Path(scratch)/'cache'), UU_BASE_GIN=str(Path(scratch)/'unused.gin'))


def run(mode, source, scratch, *arguments):
    out = Path(scratch)/f'{mode}-{len(list(Path(scratch).glob(mode+"-*.json")))}.json'
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), f'--{mode}-helper', str(out), *map(str, arguments)],
                            cwd=scratch, env=environment(source, scratch), capture_output=True, text=True, timeout=3600)
    if result.returncode:raise RuntimeError(f'{mode} helper exited {result.returncode}: {result.stderr[-3000:]}')
    return json.loads(out.read_text())


def compare(root, scratch, reward, worker_source=WORKER_SOURCE, loader_source=LOADER_SOURCE):
    """Both paths on every POV under root/gen9uu; counts, mismatching decisions and both reward columns."""
    (Path(scratch)/'cache').mkdir(exist_ok=True)
    files = sorted(str(p) for p in (Path(root)/'gen9uu').glob('*.json.lz4'))
    if not files:raise ValueError(f'No trajectories under {root}/gen9uu')
    w = run('worker', worker_source, scratch, *files)
    l = run('loader', loader_source, scratch, root, reward, *files)
    summary = dict(workerReward=w['rewardFunction'], loaderReward=l['bound']['rewardFunction'], workerTree=w['tree'],
                   loaderTree=l['tree'], loaderDefaultReward=l['defaultReward'], workerSha256=w['workerSha256'], files=len(files), decisions=0,
                   mismatchedDecisions=0, maxAbsDifference=0.0, mismatches=[], rewards={})
    for path in files:
        rows, loaded = w['files'][path], l['files'][path]
        if len(loaded) != len(rows)+1 or len(rows) != len(read_replay(path)['actions'])-1:
            raise ValueError(f'Decision count differs: {path}')
        summary['rewards'][Path(path).name] = dict(worker=[r['rl2'][0] for r in rows], loader=[x[0] for x in loaded[:-1]])
        for t, (row, vector) in enumerate(zip(rows, loaded)):
            if row['time'] != t:raise ValueError(f'Worker time index differs: {path} {t}')
            difference = max(abs(x-y) for x, y in zip(row['rl2'], vector)) if len(row['rl2']) == len(vector) else float('inf')
            summary['decisions'] += 1;summary['maxAbsDifference'] = max(summary['maxAbsDifference'], difference)
            if difference > TOLERANCE:
                summary['mismatchedDecisions'] += 1
                summary['mismatches'].append(dict(file=Path(path).name, decision=t, worker=row['rl2'][0], loader=vector[0]))
    return summary


# ---------------------------------------------------------------- synthetic G3 trajectories

PLAYER = ['pikachu', 'charizard', 'blastoise', 'venusaur', 'snorlax', 'gengar']
OPPONENT = ['dragonite', 'garchomp', 'metagross', 'scizor', 'tyranitar', 'heatran']
MOVES = ['tackle', 'thunderbolt', 'surf', 'earthquake']


def mon(name, hp, species=None):
    moves = [dict(name=m, move_type='normal', category='physical', base_power=80, accuracy=1.0, priority=0,
                  current_pp=16, max_pp=16) for m in MOVES]
    return dict(name=name, hp_pct=hp, types='normal notype', item='leftovers', ability='pressure', lvl=100,
                status='nostatus', effect='noeffect', moves=moves, atk_boost=0, spa_boost=0, def_boost=0, spd_boost=0,
                spe_boost=0, accuracy_boost=0, evasion_boost=0, base_atk=80, base_spa=80, base_def=80, base_spd=80,
                base_spe=80, base_hp=80, tera_type='notype', base_species=species or name)


def state(active, switches, opponent, opponents_remaining, player_remaining, forced=False, end=None):
    nomove = dict(name='nomove', move_type='nomove', category='nomove', base_power=0, accuracy=1.0, priority=0,
                  current_pp=0, max_pp=0)
    won, lost = end == 'WIN', end == 'LOSS'
    return dict(format='gen9uu', player_active_pokemon=active, opponent_active_pokemon=opponent,
                available_switches=switches, player_prev_move=nomove, opponent_prev_move=nomove,
                opponents_remaining=opponents_remaining, player_conditions='noconditions',
                opponent_conditions='noconditions', weather='noweather', battle_field='nofield', forced_switch=forced,
                battle_won=won, battle_lost=lost, can_tera=True, opponent_teampreview=list(OPPONENT),
                player_remaining=player_remaining, battle_complete=end is not None,
                terminal_score={'WIN':1.0, 'LOSS':0.0, 'DRAW':0.5}.get(end))


def synthetic_pov(end):
    """Every turn type of the reward diagnostic, as the self-play server stores it (batch_server.Session.finish)."""
    bench = lambda first, count:[mon(n, 1.0) for n in PLAYER[first:first+count]]
    o = lambda i, hp:mon(OPPONENT[i], hp)
    s = [state(mon('pikachu', 1.0), bench(1, 5), o(0, 1.0), 6, 6),                 # 0 first decision
         state(mon('pikachu', 0.7), bench(1, 5), o(0, 0.4), 6, 6),                 # 1 damage both ways
         state(mon('pikachu', 0.7), bench(1, 5), o(1, 1.0), 5, 6),                 # 2 opponent faint
         state(mon('pikachu', 0.0), bench(1, 5), o(1, 1.0), 5, 5, forced=True),    # 3 own faint, forced switch
         state(mon('charizard', 1.0), bench(2, 4), o(1, 1.0), 5, 5),               # 4 menu shrinks after the faint
         state(mon('charizard', 0.9), bench(2, 3), o(1, 1.0), 5, 5),               # 5 menu shrink, no faint (trap)
         state(mon('charizard', 0.9), bench(2, 4), o(1, 1.0), 5, 5),               # 6 menu restored
         state(mon('charizard', 0.9), bench(2, 4), o(3, 1.0), 3, 5),               # 7 two opponents faint at once
         state(mon('zoroark', 0.5), bench(2, 4), o(3, 0.6), 3, 5),                 # 8 own active not on the menu
         state(mon('charizard', 0.9), bench(2, 4), o(4, 1.0), 3, 5)]               # 9 opponent switches, prev not found
    final = state(mon('charizard', 0.2), bench(2, 4), o(4, 0.0), 2 if end == 'WIN' else 3, 0 if end == 'LOSS' else 5, end=end)
    actions = [0, 1, 2, 5, 9, 3, 6, 10, 4, 12]
    return dict(schema='uu-native-replay@2', states=s+[final], actions=actions+[-1], complete=True, outcome=end,
                terminal_score=final['terminal_score'])


# AggressiveShapedReward on synthetic_pov: hp_change + 2*(opponent faint - menu shrink), binary per decision.
EXPECTED_AGGRESSIVE = [0.0, 0.6-0.3, 2.0, -0.7, -2.0, -0.1-2.0, 0.0, 2.0, 0.4, 0.0]
# DefaultShapedReward (the paper's reward, a registered alternative) weighs every faint and menu shrink 1, not 2:
# it differs exactly at the opponent faint (2), the shrink after the own faint (4), the trap shrink (5) and the
# double faint (7). The retired RosterShapedReward must not resolve at all.
OTHER_REWARD = 'DefaultShapedReward'
OTHER_ONLY_DECISIONS = {2, 4, 5, 7}


def write_synthetic(root):
    import lz4.frame
    pile = Path(root)/'gen9uu';pile.mkdir(parents=True)
    for i, end in enumerate(['WIN', 'LOSS', 'DRAW']):
        side = 'p1' if i % 2 == 0 else 'p2'
        name = f'metamon-gen9uu-synthetic-{i:06d}_Unrated_{side}_vs_other_01-01-2026_{end}.json.lz4'
        with lz4.frame.open(str(pile/name), 'wb') as f:f.write(json.dumps(synthetic_pov(end)).encode())


# ---------------------------------------------------------------- tests

class RewardConfiguration(unittest.TestCase):
    """The trainer runs only the reward its frozen identity names, and generation runs only the served one."""

    def test_identity_must_name_the_reward_and_match_the_trainer(self):
        from generation_train import SERVED_REWARD, check_reward
        trainer = ['--base_model', 'UUKakuna', '--reward_function', SERVED_REWARD]
        self.assertEqual(check_reward(dict(purpose='generation', rewardFunction=SERVED_REWARD), trainer), SERVED_REWARD)
        with self.assertRaisesRegex(ValueError, 'must name the training reward'):check_reward(dict(purpose='generation'), trainer)
        with self.assertRaisesRegex(ValueError, 'must name the training reward'):
            check_reward(dict(purpose='generation', rewardFunction=None), trainer)
        with self.assertRaisesRegex(ValueError, 'differs from the frozen identity'):
            check_reward(dict(purpose='generation', rewardFunction=SERVED_REWARD), trainer[:2])
        with self.assertRaisesRegex(ValueError, 'differs from the frozen identity'):
            check_reward(dict(purpose='generation', rewardFunction=SERVED_REWARD), trainer+['--reward_function', SERVED_REWARD])
        with self.assertRaisesRegex(ValueError, 'differs from the frozen identity'):
            check_reward(dict(purpose='qualification', rewardFunction='DefaultShapedReward'), trainer)

    def test_generation_training_refuses_any_other_reward(self):
        from generation_train import check_reward
        other = ['--reward_function', 'DefaultShapedReward']
        with self.assertRaisesRegex(ValueError, 'must use the served reward AggressiveShapedReward, not DefaultShapedReward'):
            check_reward(dict(purpose='generation', rewardFunction='DefaultShapedReward'), other)
        # A qualification fixture may still name another class explicitly.
        self.assertEqual(check_reward(dict(purpose='monitor-test', rewardFunction='DefaultShapedReward'), other), 'DefaultShapedReward')

    def test_the_served_reward_is_aggressive(self):
        # Training must use the advisor's AggressiveShapedReward; a silent switch must fail here.
        from generation_train import SERVED_REWARD
        self.assertEqual(SERVED_REWARD, 'AggressiveShapedReward')

    def test_reserve_scoring_requires_the_served_reward(self):
        # G3 reserve diagnostics compute return targets with the source's default reward; they must match G3 training.
        from generation_train import SERVED_REWARD
        from score_reserve_job import RESERVE_REWARD, require_served_reward
        from metamon.interface import DefaultShapedReward
        from metamon.rl.pretrained import UUKakuna
        self.assertEqual(RESERVE_REWARD, SERVED_REWARD)
        with mock.patch.dict(os.environ, UU_BASE_GIN='unused.gin'):
            self.assertEqual(require_served_reward(UUKakuna()), SERVED_REWARD)
        with self.assertRaisesRegex(ValueError, 'requires AggressiveShapedReward, not DefaultShapedReward'):
            require_served_reward(SimpleNamespace(reward_function=DefaultShapedReward()))

    def test_the_fork_has_one_default_reward_and_no_roster(self):
        # A run that forgets --reward_function falls back to the base model's class: it must be the served one,
        # and the retired G3 roster recipe must not resolve by name.
        from generation_train import SERVED_REWARD
        from metamon.interface import get_reward_function, get_reward_function_names
        from metamon.rl.pretrained import Kakuna, UUKakuna
        with mock.patch.dict(os.environ, UU_BASE_GIN='unused.gin'):
            self.assertEqual({type(m().reward_function).__name__ for m in (Kakuna, UUKakuna)}, {SERVED_REWARD})
        self.assertNotIn('RosterShapedReward', get_reward_function_names())
        with self.assertRaisesRegex(ValueError, "Unknown reward function 'RosterShapedReward'"):
            get_reward_function('RosterShapedReward')

    def test_live_loader_reward_must_be_the_identity_reward(self):
        from generation_train import bind_reward
        from metamon.interface import AggressiveShapedReward, DefaultShapedReward
        member = lambda reward:SimpleNamespace(parsed_replay_dset=SimpleNamespace(reward_function=reward), _process_data=None)
        mixture = lambda *rewards:SimpleNamespace(dataset=SimpleNamespace(all_datasets=[member(r) for r in rewards]))
        self.assertEqual(bind_reward(mixture(AggressiveShapedReward(), AggressiveShapedReward()), 'AggressiveShapedReward'),
                         dict(rewardFunction='AggressiveShapedReward', datasets=2))
        with self.assertRaisesRegex(ValueError, r"Live loader reward \['AggressiveShapedReward', 'DefaultShapedReward'\]"):
            bind_reward(mixture(AggressiveShapedReward(), DefaultShapedReward()), 'AggressiveShapedReward')
        with self.assertRaisesRegex(ValueError, 'Live loader reward'):bind_reward(mixture(DefaultShapedReward()), 'AggressiveShapedReward')

    def test_portable_generation_training_requires_an_explicit_reward(self):
        import finetune_portable
        with tempfile.TemporaryDirectory() as run:
            argv = ['finetune_portable', '--run', run, '--name', 'g3', '--mix', 'mix.yaml', '--epochs', '1', '--steps', '1',
                    '--every', '1', '--generation-training']
            with mock.patch.object(sys, 'argv', argv), self.assertRaisesRegex(ValueError, 'requires an explicit --reward-function'):
                finetune_portable.main()
            self.assertEqual(list(Path(run).iterdir()), [])  # refused before writing anything


@unittest.skipUnless(WORKER_SOURCE and LOADER_SOURCE,
                     'Native parity: set UU_REWARD_PARITY_WORKER_SOURCE and UU_REWARD_PARITY_LOADER_SOURCE (reported as skipped otherwise)')
class LoaderWorkerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-reward-parity-');root = Path(cls.tmp.name)
        write_synthetic(root/'pile')
        cls.aggressive = compare(root/'pile', root, 'AggressiveShapedReward')
        cls.other = compare(root/'pile', root, OTHER_REWARD)
        try:
            run('loader', LOADER_SOURCE, root, root/'pile', 'RosterShapedReward')
        except RuntimeError as error:
            cls.retired = str(error)
        else:
            cls.retired = None

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_worker_is_the_pinned_live_worker_feeding_the_served_reward(self):
        from generation_train import SERVED_REWARD
        s = self.aggressive
        self.assertEqual((s['workerReward'], s['workerTree']),
                         (SERVED_REWARD, json.loads((HERE/'source-pins.json').read_text())['metamon']['tree_sha256']))

    def test_aggressive_loader_matches_the_worker_at_every_decision(self):
        s = self.aggressive
        self.assertEqual((s['files'], s['decisions'], s['mismatchedDecisions']), (3, 30, 0), s['mismatches'])
        self.assertLessEqual(s['maxAbsDifference'], TOLERANCE)

    def test_both_paths_compute_the_aggressive_rule(self):
        # Faint timing, trap shrink, binary multi-faint and species changes, value by value.
        for name, columns in self.aggressive['rewards'].items():
            for column in ('worker', 'loader'):
                for t, (got, want) in enumerate(zip(columns[column], EXPECTED_AGGRESSIVE)):
                    self.assertAlmostEqual(got, want, places=5, msg=f'{name} {column} decision {t}')

    def test_another_reward_in_the_loader_is_caught(self):
        s = self.other
        self.assertEqual(s['loaderReward'], OTHER_REWARD)
        self.assertEqual({m['decision'] for m in s['mismatches']}, OTHER_ONLY_DECISIONS)
        self.assertEqual(s['mismatchedDecisions'], 3*len(OTHER_ONLY_DECISIONS))

    def test_loader_tree_defaults_to_the_served_reward_and_refuses_roster(self):
        from generation_train import SERVED_REWARD
        self.assertEqual(self.aggressive['loaderDefaultReward'], SERVED_REWARD)
        self.assertIsNotNone(self.retired, 'The loader tree resolved the retired RosterShapedReward')
        self.assertIn("Unknown reward function 'RosterShapedReward'", self.retired)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--worker-helper':return worker_helper(sys.argv[2], sys.argv[3:])
    if len(sys.argv) > 1 and sys.argv[1] == '--loader-helper':return loader_helper(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    if len(sys.argv) > 1 and sys.argv[1] == '--compare':
        root, out = Path(sys.argv[2]), Path(sys.argv[3])
        reward = sys.argv[4] if len(sys.argv) > 4 else 'AggressiveShapedReward'
        if out.exists():raise ValueError(f'{out} exists')
        with tempfile.TemporaryDirectory(prefix='uu-reward-parity-') as scratch:summary = compare(root, scratch, reward)
        out.write_text(json.dumps(summary, indent=1)+'\n')
        print(json.dumps({k:summary[k] for k in ('workerReward', 'loaderReward', 'files', 'decisions', 'mismatchedDecisions', 'maxAbsDifference')}))
        sys.exit(1 if summary['mismatchedDecisions'] else 0)
    unittest.main()


if __name__ == '__main__':
    main()
