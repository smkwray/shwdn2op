"""A transferred slot is accepted only if the collector played it with its own policySeed-derived seed."""
import copy
import unittest

from slot_seed import check_start, match_seed

# (policySeed, seed the explicit-slot collector actually used), recorded by real production starts.
GOLDEN = [(3210919541, [59476, 29960, 55022, 64924]), (473612897, [32106, 4157, 1787, 51520]),
          (2564852074, [2475, 56417, 6516, 8115]), (2127527191, [49286, 3628, 45415, 48717])]

SLOT = {'id': 'g3d4-train-000001', 'families': {'p1': 'fam-a', 'p2': 'fam-b'}, 'models': {'p1': 'recent', 'p2': 'learner'},
        'policySeed': 2127527191, 'split': 'train', 'opponentGroup': 'recent', 'learnerSeat': 'p2'}


def start(slot):
    return {'id': slot['id'], 'slot': copy.deepcopy(slot), 'seed': match_seed(slot['policySeed']), 'policySeed': slot['policySeed'],
            'families': dict(slot['families']), 'actors': {side: {'name': slot['models'][side]} for side in ('p1', 'p2')}}


class SlotSeed(unittest.TestCase):
    def test_derivation_matches_the_collector(self):
        for policy_seed, seed in GOLDEN:self.assertEqual(match_seed(policy_seed), seed)

    def test_slot_without_declared_vector_is_checked_exactly(self):
        check_start(start(SLOT), SLOT)
        row = start(SLOT);row['seed'] = [0, 0, 0, 0]
        with self.assertRaisesRegex(AssertionError, 'derived'):check_start(row, SLOT)

    def test_declared_vector_must_agree(self):
        slot = SLOT | {'matchSeedVector': [1, 2, 3, 4]}
        with self.assertRaisesRegex(AssertionError, 'disagrees'):check_start(start(slot), slot)
        slot = SLOT | {'matchSeedVector': match_seed(SLOT['policySeed'])}
        check_start(start(slot), slot)

    def test_identity_drift_is_rejected(self):
        for mutate in (lambda r:r['actors']['p2'].update(name='G0'), lambda r:r['families'].update(p1='fam-c'),
                       lambda r:r.update(policySeed=1), lambda r:r['slot'].update(split='reserve')):
            row = start(SLOT);mutate(row)
            with self.assertRaises(AssertionError):check_start(row, SLOT)


if __name__ == '__main__':unittest.main()
