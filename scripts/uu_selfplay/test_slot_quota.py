import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import slot_quota as sq


def slot(i, split, group, seat, p1, p2):
    return dict(id=f'{split}-{i:03}', split=split, opponentGroup=group, learnerSeat=seat, families=dict(p1=p1, p2=p2),
                models={seat: 'learner'}, policySeed=i)


# Three families A, B, C. Train e34/p1 cycles all three (A twice); reserve e34/p1 never seats C as learner; reserve
# e34/p2 never seats A as learner but seats A twice as opponent (over its cap of 1) and B, C never as opponent.
ROWS = [slot(0, 'train', 'e34', 'p1', 'A', 'B'), slot(1, 'train', 'e34', 'p1', 'B', 'C'),
        slot(2, 'train', 'e34', 'p1', 'C', 'A'), slot(3, 'train', 'e34', 'p1', 'A', 'B'),
        slot(4, 'reserve', 'e34', 'p1', 'A', 'B'), slot(5, 'reserve', 'e34', 'p1', 'B', 'C'),
        slot(6, 'reserve', 'e34', 'p2', 'A', 'C'), slot(7, 'reserve', 'e34', 'p2', 'A', 'B'),
        slot(8, 'qualification', 'e34', 'p1', 'A', 'B')]


def run(slot_files, receipts=()):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = sq.main([*map(str, slot_files), *[x for r in receipts for x in ('--expect', str(r))]])
    return code, json.loads(out.getvalue())


class SlotQuota(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.d = Path(self.tmp.name)
        self.slots = self.d / 'slots.json';self.slots.write_text(json.dumps(ROWS))

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, value):
        (self.d / name).write_text(json.dumps(value));return self.d / name

    def test_counts_and_caps_cover_every_family_including_absent_ones(self):
        # Why: a family cap is a claim about every family in the plan. A family that never sits in a cell's learner seat
        # is a 0 there, not a missing row: dropping it would report a balanced cell that is not.
        code, out = run([self.slots])
        self.assertEqual(code, 0)
        self.assertEqual((out['games'], out['train'], out['reserve'], out['families']), (8, 4, 4, 3))
        self.assertEqual(out['counts'], {"('qualification', 'e34')": 1, "('reserve', 'e34')": 4, "('train', 'e34')": 4})
        self.assertEqual(out['learnerFamilyCap'], {'reserve/e34/p1': dict(min=0, max=1), 'reserve/e34/p2': dict(min=0, max=1),
                                                   'train/e34/p1': dict(min=1, max=2)})
        self.assertEqual(out['allPOVFamilyMargins']['train/e34/p1'], dict(min=2, max=3))
        self.assertEqual(out['maximumMarginSpread'], 1)

    def test_reserve_deficits_fill_both_rosters_to_the_declared_cap(self):
        # Why: one extra battle adds one family to each roster, so the battles a cell needs are the larger of its learner
        # and opponent shortfalls against the cell's cap, never just the learner side.
        _, out = run([self.slots])
        self.assertEqual(out['opponentMix'], {'e34': 4});self.assertEqual(out['learnerSeats'], {'p1': 2, 'p2': 2})
        self.assertEqual(out['learnerFamilyGameRange'], [1, 2])  # reserve learners: B twice, A and C once
        # Cap 1 each. e34:p1 learner {A, B} -> C short 1; opponent {B, C} -> A short 1. e34:p2 learner {C, B} -> A short
        # 1; opponent {A, A} -> B and C short 1 each, and A's surplus never offsets them -> 2.
        self.assertEqual(out['bothRosterFamilyCellDeficits'], {'e34:p1': 1, 'e34:p2': 2})
        self.assertEqual(out['neededAdditionalBattles'], 3)

    def test_receipt_must_match_and_share_a_key(self):
        # Why: the checker exists to catch a receipt that no longer matches its slots; a receipt that shares no key with
        # the recomputation proves nothing and must not pass.
        _, out = run([self.slots])
        good = self.write('good.json', dict(pass_=True, counts=out['counts'], learnerFamilyCap=out['learnerFamilyCap']))
        code, res = run([self.slots], [good])
        self.assertEqual(code, 0);self.assertEqual(res['receipts'][str(good)]['ignored'], ['pass_'])
        cap = json.loads(json.dumps(out['learnerFamilyCap']));cap['train/e34/p1']['max'] = 1
        bad = self.write('bad.json', dict(counts=out['counts'], learnerFamilyCap=cap))
        code, res = run([self.slots], [good, bad])
        self.assertEqual(code, 1);self.assertEqual(res['receipts'][str(bad)]['differ'], ['learnerFamilyCap'])
        empty = self.write('empty.json', dict(method='prose only'))
        self.assertEqual(run([self.slots], [empty])[0], 1)

    def test_duplicate_or_malformed_slots_are_refused(self):
        # Why: a slot counted twice inflates every count and cap it touches; a row without a seat cannot be placed in a cell.
        twice = self.write('twice.json', ROWS[:1])
        with self.assertRaisesRegex(SystemExit, 'duplicate slot id train-000'):
            run([self.slots, twice])
        broken = self.write('broken.json', [dict(ROWS[0], learnerSeat=None)])
        with self.assertRaisesRegex(SystemExit, 'learnerSeat'):
            run([broken])


if __name__ == '__main__':
    unittest.main()
