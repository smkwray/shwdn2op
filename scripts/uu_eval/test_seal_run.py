"""The seal must catch any change to a finished unit's result files or the run inputs after they were sealed, and
must never seal a unit that is still running (its files are still being written)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seal_run  # noqa: E402


def make_run(root, units, declared=None):
    run = root / 'run'
    for name in seal_run.RUN_FILES:
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text(json.dumps({'file': name}))
    (run / 'config.json').write_text(json.dumps({'units': [{'unit': u, 'games': 1} for u in (declared or units)]}))
    for unit, phase in units.items():
        (run / 'units' / unit / 'worker-0').mkdir(parents=True)
        (run / 'units' / f'{unit}.json').write_text(json.dumps({'unit': unit, 'phase': phase}))
        for rel in seal_run.UNIT_FILES:
            (run / 'units' / unit / rel).write_text(f'{unit} {rel}\n')
    return run


class Seal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = make_run(self.root, {'u000': 'COMPLETE', 'u001': 'FAILED_RETAINED', 'u002': 'RUNNING'})
        self.ledger = self.root / 'ops' / 'seals.jsonl'

    def call(self, action):
        return seal_run.main([action, str(self.run), '--ledger', str(self.ledger)])

    def test_seals_finished_units_and_inputs_once_and_never_a_running_unit(self):
        self.assertEqual(self.call('seal'), 0)
        scopes = [r['scope'] for r in map(json.loads, self.ledger.read_text().splitlines()) if r['kind'] == 'seal']
        self.assertEqual(sorted(scopes), ['run', 'u000', 'u001'])
        self.assertEqual(self.call('seal'), 0)  # idempotent: nothing sealed twice
        scopes2 = [r['scope'] for r in map(json.loads, self.ledger.read_text().splitlines()) if r['kind'] == 'seal']
        self.assertEqual(sorted(scopes2), sorted(scopes))
        (self.run / 'units' / 'u002' / 'worker-0' / 'games.jsonl').write_text('still being written\n')
        self.assertEqual(self.call('verify'), 0)  # a running unit's files are not under seal

    def test_any_change_after_sealing_is_a_mismatch(self):
        self.call('seal')
        for mutate in (lambda: (self.run / 'units/u000/worker-0/games.jsonl').write_text('u000 changed outcome\n'),
                       lambda: (self.run / 'slots.json').write_text('{}'),
                       lambda: (self.run / 'units/u001/worker-0/games-started.jsonl').unlink(),
                       lambda: (self.run / 'units/u000.json').write_text(json.dumps({'phase': 'RUNNING'}))):
            with self.subTest():
                self.run = make_run(self.root / f'r{len(list(self.root.iterdir()))}', {'u000': 'COMPLETE', 'u001': 'FAILED_RETAINED'})
                self.ledger = self.run.parent / 'seals.jsonl'
                self.assertEqual(self.call('seal'), 0)
                mutate()
                self.assertEqual(self.call('verify'), 3)

    def test_final_refuses_while_any_unit_is_unfinished_and_the_ledger_must_be_outside_the_run(self):
        with self.assertRaises(SystemExit):
            self.call('final')
        with self.assertRaises(SystemExit):
            seal_run.main(['seal', str(self.run), '--ledger', str(self.run / 'seals.jsonl')])


    def test_final_requires_every_declared_unit_and_nothing_else(self):
        # Why: final is the claim that the whole run finished; a unit that never started has no status file, so
        # enumerating status files alone would certify a fresh or partly started run as complete.
        for name, units, declared in (('fresh run', {}, ['u000', 'u001']),
                                      ('missing unit', {'u000': 'COMPLETE'}, ['u000', 'u001']),
                                      ('undeclared unit', {'u000': 'COMPLETE', 'u009': 'COMPLETE'}, ['u000'])):
            with self.subTest(name):
                self.run = make_run(self.root / name.replace(' ', '-'), units, declared)
                self.ledger = self.run.parent / 'seals.jsonl'
                with self.assertRaises(SystemExit):
                    self.call('final')
                self.assertFalse(self.ledger.exists(), 'nothing sealed on a refused final')
        self.run = make_run(self.root / 'done', {'u000': 'COMPLETE', 'u001': 'FAILED_RETAINED'})
        self.ledger = self.run.parent / 'seals.jsonl'
        self.assertEqual(self.call('final'), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
