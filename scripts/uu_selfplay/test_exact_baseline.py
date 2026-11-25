"""Exact value baseline for the actor's advantage (MetamonFinetuneAgent.exact_value_baseline).

The fine-tuner weights imitation by f(A) with A = mean_C Q(s, a_data) - V(s). amago estimates V(s) from a few sampled
actions; with the flag set the agent uses the exact policy expectation sum_a pi(a|s) mean_C Q(s, a). These tests pin:
  * the agent's copy of amago's forward equals amago's own forward bit for bit when the flag is off (same loss, same
    advantage handed to the filter), so the flag changes nothing but the value term;
  * with the flag on, the advantage the trainer hands to its filter equals an independently computed exact sum
    (red on a runtime without the flag: its advantage is the sampled estimate);
  * the random stream after an exact step is the same as after a sampled step;
  * the monitor's critic weights use the trainer's estimator.

Native CPU run in the metamon runtime: set UU_NATIVE_MONITOR_TESTS=1 (reported as skipped otherwise).
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_generation_monitor as tgm  # noqa: E402


def build(fixture):
    import torch
    from metamon.rl.pretrained import get_pretrained_model
    from metamon.rl.train import create_offline_rl_trainer
    from metamon.rl.dataset_config import load_dataset_config, build_dataset
    torch.manual_seed(11);pretrained = get_pretrained_model('UUKakuna')
    dataset = build_dataset(load_dataset_config(str(fixture / 'mix.yaml')), pretrained.observation_space,
                            pretrained.action_space, pretrained.reward_function)
    e = create_offline_rl_trainer(ckpt_dir=str(fixture / 'build'), run_name='build',
        model_gin_config=pretrained.model_gin_config_path, train_gin_config=str(fixture / 'tiny.gin'),
        obs_space=pretrained.observation_space, action_space=pretrained.action_space,
        reward_function=pretrained.reward_function, amago_dataset=dataset, eval_gens=[],
        dloader_workers=0, epochs=1, steps_per_epoch=1, batch_size_per_gpu=2,
        manual_gin_overrides=pretrained.gin_overrides)
    e.start()
    return e


def independent_advantage(p, batch):
    """mean_C Q(s, a_data) - sum_a pi(a|s) mean_C Q(s, a), computed here from the agent's modules, not its forward."""
    import torch
    import torch.nn.functional as F
    from einops import repeat
    from amago.nets.policy_dists import DiscreteLikeContinuous
    with torch.no_grad():
        o = p.tstep_encoder(obs=batch.obs, rl2s=batch.rl2s)
        s_rep, _ = p.traj_encoder(seq=o, time_idxs=batch.time_idxs, hidden_state=None)
        dist = DiscreteLikeContinuous(p.actor(s_rep, straight_from_obs={k: batch.obs[k] for k in p.pass_obs_keys_to_actor}))
        G = len(p.gammas)
        a = repeat(F.pad(batch.actions.clamp(0, 1.), (0, 0, 0, 1), 'replicate'), f'b l a -> b l {G} a')
        a = p.actor.policy_dist.action_from_buffer(a)
        q_data = p.critics.bin_dist_to_raw_vals(p.critics(s_rep, a.unsqueeze(0))).squeeze(0).mean(2)
        probs = dist.probs;B, L, _, D = probs.shape
        eye = torch.eye(D).reshape(D, 1, 1, 1, D).expand(D, B, L, G, D)
        q_all = p.critics.bin_dist_to_raw_vals(p.critics(s_rep, eye)).mean(3)
        return q_data - (probs.permute(3, 0, 1, 2).unsqueeze(-1) * q_all).sum(0)


def helper(fixture):
    """Subprocess body: build the tiny native trainer, then compare forwards on one batch."""
    import copy
    import torch
    from amago.agent import MultiTaskAgent
    from amago.loading import MAGIC_PAD_VAL
    fixture = Path(fixture);torch.set_num_threads(1);tgm.synthetic_loader()
    import functools, generation_train
    torch.distributions.Distribution.set_default_validate_args(False)  # as generation_train sets it before training
    e = build(fixture);p = e.policy;p.eval()  # eval: SigmaReparam's power iteration and dropout mutate/draw only in training mode
    p._nstep_fn = functools.partial(generation_train.bounded_nstep_return, n=p.n_step)  # as generation_train installs it
    p.popart.update_stats = lambda *args, **kwargs: None  # every forward here reads one fixed normalization state
    batch = next(iter(e.train_dloader))
    filt = p.fbc_filter_func;seen = []
    original = type(filt).__call__
    def record(self, adv):
        seen.append(adv.detach().clone());return original(self, adv)
    type(filt).__call__ = record
    filt.set_mask(~(batch.rl2s == MAGIC_PAD_VAL).all(-1, keepdim=True) & ~batch.obs['missing_action_mask'])

    filter0 = copy.deepcopy(filt)
    def run(fn):  # each forward starts from the same filter state (the filter may keep running statistics)
        p.fbc_filter_func = copy.deepcopy(filter0);seen.clear();torch.manual_seed(5)
        with torch.no_grad():loss = fn()
        return loss.detach().clone(), seen[-1], torch.get_rng_state().clone()
    out = {}
    ref_loss, ref_adv, ref_rng = run(lambda: MultiTaskAgent.forward(p, batch, False))
    has_copy = hasattr(p, '_amago_forward')
    if has_copy:
        copy_loss, copy_adv, _ = run(lambda: p._amago_forward(batch, False, exact=False))
        out['copyAdvantageEqual'], out['copyLossEqual'] = bool(torch.equal(copy_adv, ref_adv)), bool(torch.equal(copy_loss, ref_loss))
        out['copyEqualsAmago'] = out['copyAdvantageEqual'] and out['copyLossEqual']
        exact_loss, exact_adv, exact_rng = run(lambda: p._amago_forward(batch, False, exact=True))
        out['rngAligned'] = bool(torch.equal(exact_rng, ref_rng))
        p.exact_value_baseline = False;off_loss, _, _ = run(lambda: p._multitask_forward(batch, False))
        out['flagOffIsAmago'] = bool(torch.equal(off_loss, ref_loss))
        out['lossDiffs'] = [float((copy_loss - ref_loss).abs().max()), float((off_loss - ref_loss).abs().max())]
    # Through the trainer's own entry point with the flag set (an attribute a runtime without the flag ignores).
    p.exact_value_baseline = True
    _, trainer_adv, _ = run(lambda: p.forward(batch, False))
    exact = independent_advantage(p, batch)
    out['trainerAdvantageIsExact'] = bool(torch.allclose(trainer_adv, exact, atol=1e-5, rtol=1e-5))
    out['trainerAdvantageMaxAbsDiff'] = float((trainer_adv - exact).abs().max())
    out['exactDiffersFromSampled'] = bool(not torch.allclose(exact, ref_adv, atol=1e-5))
    # The monitor's copy for one critic set (the live modules) must use the trainer's estimator.
    import generation_monitor as gm
    class Monitor:
        def __init__(self):self.e = e;self.critics = {'live': dict(tstep_encoder=p.tstep_encoder, traj_encoder=p.traj_encoder,
                                                                    actor=p.actor, critics=p.critics)}
        def device(self):return torch.device('cpu')
    with torch.no_grad():monitor = gm.ProductionMonitor._critic_weights(Monitor(), 'live', batch)
    fresh = copy.deepcopy(p.fbc_filter_func);fresh.set_mask(None);fresh.set_delta_log(None)
    expected = original(fresh, exact)[:, :-1, ...].float()
    out['monitorUsesExact'] = bool(torch.allclose(monitor, expected, atol=1e-5, rtol=1e-5))
    print('RESULT ' + json.dumps(out))


@unittest.skipUnless(os.environ.get('UU_NATIVE_MONITOR_TESTS') == '1',
                     'Native CPU run: set UU_NATIVE_MONITOR_TESTS=1 in the metamon runtime (reported as skipped otherwise)')
class ExactBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='uu-exact-baseline-');f = Path(cls.tmp.name)
        root = f / 'data/pile-0/UUKakuna/metamon';pile = root / 'gen9uu';pile.mkdir(parents=True);(f / 'cache').mkdir()
        for i in range(8):
            (pile / f'gen9uu-{100 + i}_1500_alpha_vs_beta_01-01-2026_WIN.json.lz4').write_text(json.dumps(dict(seed=i, turns=6 + i)))
        (f / 'tiny.gin').write_text(tgm.TINY_GIN.format(finetune=tgm.VENDOR / 'metamon/rl/configs/training/finetune.gin'))
        (f / 'mix.yaml').write_text(f'replay_weight: 0.0\nformats: [gen9uu]\ncustom_replays:\n  - dir: {root}\n    weight: 1.0\n')
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--exact-helper', str(f)], env=tgm.environment(f),
                           capture_output=True, text=True, timeout=1800)
        line = [l for l in r.stdout.splitlines() if l.startswith('RESULT ')]
        if r.returncode != 0 or not line:raise RuntimeError(f'helper failed (rc {r.returncode}): {r.stderr[-3000:]}')
        cls.result = json.loads(line[-1][7:])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_copied_forward_equals_amago_when_off(self):
        self.assertTrue(self.result.get('copyEqualsAmago'), self.result)
        self.assertTrue(self.result.get('flagOffIsAmago'), self.result)

    def test_trainer_advantage_is_the_exact_policy_expectation(self):
        self.assertTrue(self.result['trainerAdvantageIsExact'], self.result)
        self.assertTrue(self.result['exactDiffersFromSampled'], self.result)

    def test_random_stream_matches_the_sampled_path(self):
        self.assertTrue(self.result.get('rngAligned'), self.result)

    def test_monitor_uses_the_trainer_estimator(self):
        self.assertTrue(self.result['monitorUsesExact'], self.result)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--exact-helper']:helper(sys.argv[2])
    else:unittest.main()
