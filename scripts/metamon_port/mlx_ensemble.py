"""Opt-in fixed two-member probability mean at the live network boundary.

Launch config args may include --ensemble-config with a device-local JSON file:
{"enabled": false} leaves the single-model path untouched. When enabled, members
is an ordered pair of {checkpoint, weights, sha256}; paths are project-relative
or absolute, under tmp/. Each original checkpoint and converted asset is verified
before loading. Use mlx_kakuna.convert(checkpoint, weights, expected=sha256) to
prepare assets. No conversion, downloading, or fallback occurs while serving.
The existing action_probs / companion shownPick and lead model remain in charge.
"""
import json
from pathlib import Path

from common import ROOT, digest

CHECKPOINTS = (
    '1f58c081e0e3430f8ae0ec4f19bf3133e7350655eb6eb9f196a123932dfae462',
    '628bbab22565540fe3e47f6c1a103f7a7c8b43a55c0c5bfbf4d4c97b8a5fc399',
)


def take_config(argv):
    index = argv.index('--ensemble-config')
    if argv.count('--ensemble-config') != 1 or index + 1 >= len(argv):
        raise ValueError('--ensemble-config requires exactly one path')
    from mlx_worker import local_path
    path = local_path(ROOT / argv[index + 1])
    del argv[index:index + 2]
    return read_config(path)


def read_config(path):
    config = json.loads(Path(path).read_text())
    if not isinstance(config, dict) or type(config.get('enabled')) is not bool:
        raise ValueError('Ensemble config needs an explicit boolean enabled')
    if not config['enabled']:
        return None
    members = config.get('members')
    if (not isinstance(members, list) or len(members) != 2
            or any(not isinstance(m, dict) or set(m) != {'checkpoint', 'weights', 'sha256'} for m in members)
            or tuple(m['sha256'] for m in members) != CHECKPOINTS):
        raise ValueError('Ensemble requires the registered ordered checkpoint pair')
    result = []
    for member in members:
        item = dict(member)
        for key in ('checkpoint', 'weights'):
            item[key] = (ROOT / member[key]).resolve()
            if not item[key].is_relative_to((ROOT / 'tmp').resolve()):
                raise ValueError('Ensemble assets must be inside project tmp/')
        result.append(item)
    return result


class MLXEnsemble:
    def __init__(self, members):
        from mlx_kakuna import MLXKakuna
        # Verify all originals before allocating either network. MLXKakuna also
        # checks each conversion's source SHA and actual safetensors digest.
        if tuple(m['sha256'] for m in members) != CHECKPOINTS:
            raise ValueError('Unregistered ensemble checkpoint pair')
        for m in members:
            if digest(m['checkpoint']) != m['sha256']:
                raise RuntimeError('Ensemble checkpoint SHA256 mismatch')
        self.members = [MLXKakuna(m['weights'], expected=m['sha256']) for m in members]
        self.metadata = {**self.members[0].metadata, 'ensemble': list(CHECKPOINTS),
                         'combination': 'equal-weight-arithmetic-probability-mean@1'}

    def step(self, obs, rl2, time_idx):
        import numpy as np
        # Each member has independent recurrent caches and receives exactly the
        # same committed-action history. Average AFTER each member's own clip.
        values = [m.step(obs, rl2, time_idx) for m in self.members]
        if any(p.shape != (13,) or not np.isfinite(p).all() or (p < 0).any()
               or abs(float(p.sum()) - 1) > 1e-5 for p in values):
            raise RuntimeError('Invalid ensemble member distribution')
        return np.stack(values).mean(axis=0, dtype=np.float32)

    def reset(self):
        for m in self.members:
            m.reset()

    def sync(self):
        for m in self.members:
            m.sync()

    def memory(self):
        # MLX counters are process-wide; summing them would double-count.
        return self.members[0].memory()
