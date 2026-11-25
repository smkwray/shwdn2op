"""Synthetic checks of the production screen builder, scorer and failure boundaries."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ensemble_v2 as screen


def rows():
    return [dict(id='slot-' + arm, slot='slot', arm=arm, pair='family-a', home='p2', homeFamily='family-a',
                 families={'p1': 'family-b', 'p2': 'family-a'}, policySeed=123,
                 models={'p1': 'O34', 'p2': model}) for arm, model in [('B0', 'H34'), ('B1', 'CAND')]]


class ScreenTests(unittest.TestCase):
    def test_exact_layout_only_changes_candidate(self):
        ref = rows()
        frozen = copy.deepcopy(ref)
        result = screen.candidate_slots(ref, 'third')
        self.assertEqual(ref, frozen)
        self.assertEqual(len(result), 1)
        r = result[0]
        self.assertEqual(r['id'], 'third-slot-B1')
        self.assertEqual(r['models'], {'p1': 'O34', 'p2': 'third'})
        for key in ('slot', 'home', 'homeFamily', 'families', 'policySeed', 'pair'):
            self.assertEqual(r[key], ref[1][key])

    def test_bad_control_pair_refused(self):
        for key, value in [('policySeed', 4), ('home', 'p1'), ('homeFamily', 'other')]:
            ref = rows()
            ref[1][key] = value
            with self.assertRaises(ValueError):
                screen.candidate_slots(ref, 'third')
        for ref in [rows()[:1], rows() + rows()[:1]]:
            with self.assertRaises(ValueError):
                screen.candidate_slots(ref, 'third')

    def test_cluster_weights_and_missing_bounds(self):
        cand = {'a1': ('a', 1), 'a2': ('a', 1), 'b1': ('b', 0)}
        base = {'a1': ('a', 0), 'a2': ('a', 0), 'b1': ('b', 1)}
        r = screen.comparison(cand, base, 7)
        self.assertEqual(r['complete']['mean'], 0)  # families, not three slots
        cand['b1'] = ('b', None)
        r = screen.comparison(cand, base, 7)
        self.assertEqual(r['complete']['mean'], 1)
        self.assertEqual(r['pessimistic']['mean'], 0)
        self.assertEqual(r['missing'], {'candidate': 1, 'control': 0})
        base['b1'] = ('b', None)
        r = screen.comparison(cand, base, 7)
        self.assertEqual(r['optimistic']['mean'], 1)
        self.assertEqual(r['pessimistic']['mean'], 0)

    def test_comparator_slot_family_drift(self):
        for control in [{}, {'a': ('wrong', 0)}]:
            with self.assertRaises(ValueError):
                screen.comparison({'a': ('right', 1)}, control, 7)

    def test_bonferroni_triage_and_incomplete_screen(self):
        base = {'pessimistic': dict(mean=.04)}
        v1 = {'pessimistic': dict(mean=.05, ci95=[.01, .1], permutationP=.024)}
        self.assertTrue(screen.eligible(base, v1, 2, True))
        self.assertFalse(screen.eligible(base, v1, 2, False))
        self.assertFalse(screen.eligible(base, v1, 4, True))
        v1['pessimistic']['permutationP'] = .025
        self.assertFalse(screen.eligible(base, v1, 2, True))
        v1['pessimistic']['permutationP'] = .001
        base['pessimistic']['mean'] = .0399
        self.assertFalse(screen.eligible(base, v1, 2, True))

    def test_no_interim_or_registration_drift(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with self.assertRaisesRegex(RuntimeError, 'NO_INTERIM_LOOK'):
                screen.score(out)
            screen.save(out / 'prereg.json', {}, True)
            (out / 'prereg.sha256').write_text('0' * 64)
            with self.assertRaisesRegex(ValueError, 'Preregistration changed'):
                screen.verify(out)

    def test_registered_string_run_paths_use_native_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            run = out / 'candidate'
            runtime = out / 'runtime'
            run.mkdir()
            runtime.mkdir()
            screen.save(out / 'runtime-manifest.json', {})
            cfg = dict(paths={'runtime': str(runtime), 'runtimeManifest': str(out / 'runtime-manifest.json')},
                       manifests={'runtimeManifest': screen.sha(out / 'runtime-manifest.json')}, units=[], unitSlots={})
            screen.save(run / 'config.json', cfg)
            reg = dict(bindings={str(run / 'config.json'): screen.sha(run / 'config.json')},
                       candidates=[{'run': str(run)}])
            screen.save(out / 'prereg.json', reg)
            (out / 'prereg.sha256').write_text(screen.sha(out / 'prereg.json'))
            self.assertEqual(screen.verify(out), reg)
            screen.save(out / 'runtime-manifest.json', {'missing.py': '0' * 64})
            with self.assertRaises((ValueError, FileNotFoundError)):
                screen.verify(out)

    def test_duplicate_and_failed_results(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            screen.save(out / 'config.json', {'units': [{'unit': 'u000'}]})
            screen.save(out / 'slots.json', rows())
            path = out / 'units/u000/worker-0/games.jsonl'
            path.parent.mkdir(parents=True)
            game = dict(id='slot-B1', slot=rows()[1], status='failed', errors=['retained'], fallbacks=[])
            path.write_text(json.dumps(game) + '\n')
            result = screen.results(out)
            self.assertEqual(result[('slot', 'B1')], ('family-a', None))
            self.assertEqual(result[('slot', 'B0')], ('family-a', None))
            path.write_text((json.dumps(game) + '\n') * 2)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                screen.results(out)

    def test_no_terminal_before_all_units_close(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            screen.save(out / 'config.json', {'units': [{'unit': 'u000'}]})
            with self.assertRaisesRegex(RuntimeError, 'Every unit'):
                screen.attempt.terminal(out)

    def test_full_score_keeps_censored_and_unstarted_slots(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            ref, cand = out / 'reference', out / 'candidate'
            reference = []
            for i in range(2):
                for r in rows():
                    r.update(id=f'{i}-' + r['id'], slot=f'slot-{i}', homeFamily=f'family-{i}')
                    reference.append(r)
            candidate = screen.candidate_slots(reference, 'third')
            for target, schedule in [(ref, reference), (cand, candidate)]:
                target.mkdir()
                screen.save(target / 'config.json', {'units': [{'unit': 'u000'}]})
                screen.save(target / 'slots.json', schedule)
                path = target / 'units/u000/worker-0/games.jsonl'
                path.parent.mkdir(parents=True)
                games = [dict(id=r['id'], slot=r, status='completed', winner='p1', errors=[], fallbacks=[])
                         for r in schedule]
                if target == cand:
                    games = games[:1]
                    games[0]['censored'] = True
                path.write_text(''.join(json.dumps(g) + '\n' for g in games))
            screen.save(cand / 'terminal-receipt.json', dict(integrityProblems=[],
                        configSha256=screen.sha(cand / 'config.json'), statesByArm={'B1': {'CENSORED': 1, 'UNSTARTED': 1}}))
            screen.save(out / 'terminal.json', {'stopped': True})
            reg = dict(reference=str(ref), candidates=[dict(name='third', run=str(cand))], estimator={'seed': 8})
            screen.save(out / 'prereg.json', reg)
            with patch.object(screen, 'verify', return_value=reg):
                result = screen.score(out)
            self.assertIsNone(result['selected'])
            self.assertFalse(result['complete'])
            self.assertEqual(result['candidates'][0]['vsV1']['missing']['candidate'], 2)
            self.assertEqual(result['candidates'][0]['vsV1']['pessimistic']['pairs'], 2)

    def test_prepare_registers_the_supplied_preexisting_knowledge(self):
        # What was known before sealing is part of the registration; it must be the config's own statement,
        # verbatim, never one written by the producer, and a config without one is refused.
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def put(path, value):
                path.parent.mkdir(parents=True, exist_ok=True)
                screen.save(path, value)
                return path
            source, runtime, ref = d / 'source', d / 'runtime', d / 'reference'
            put(source / 'metamon/__init__.py', {})
            put(runtime / 'scripts/x.py', {})
            manifest = put(d / 'runtime-manifest.json', {'scripts/x.py': screen.sha(runtime / 'scripts/x.py')})
            put(d / 'node_modules/pokemon-showdown/package.json', {})
            paths = dict(block=str(put(d / 'block.json', dict(certification=False, exposure='EXPOSED_DEVELOPMENT',
                                                                families=[]))),
                         source=str(source), runtime=str(runtime), runtimeManifest=str(manifest), pool=str(d / 'pool'),
                         nodeModules=str(d / 'node_modules'), lead=str(put(d / 'lead.json', {})))
            put(ref / 'config.json', dict(mode='qualification', ledger=None, units=[{'unit': 'u000'}], paths=paths))
            homes = [f'family-{i}' for i in range(95)]
            put(ref / 'slots.json', [dict(id=f's{i}-{arm}', slot=f's{i}', arm=arm, pair=f'p{i}', home='p2',
                                          homeFamily=homes[i % 95], families={'p1': 'x', 'p2': homes[i % 95]},
                                          policySeed=i, models={'p1': 'O34', 'p2': model})
                                     for i in range(376) for arm, model in (('B0', 'H34'), ('B1', 'CAND'))])
            weights = str(put(d / 'policy.pt', {}))
            put(ref / 'policies.json', [dict(name='CAND', path=weights, actorEnsemble={'members': [
                dict(name='v1', path=weights, epoch=1, sha256='0' * 64, policyId='v1')]}),
                                        dict(name='H34', path=weights), dict(name='O34', path=weights)])
            put(ref / 'terminal-receipt.json', {})
            put(ref / 'units/u000/worker-0/games.jsonl', {})
            listing = ''.join(f'{screen.sha(p)}  {p.relative_to(source).as_posix()}\n'
                              for p in sorted((source / 'metamon').rglob('*')))
            bindings = put(d / 'bindings.json', dict(
                observationBackend={'metamonFork': {'treeSha256': hashlib.sha256(listing.encode()).hexdigest()}},
                controller={'runtime': {'manifestSha256': screen.sha(manifest)}}))
            prior = put(d / 'reference-prereg.json', dict(run={'configSha256': screen.sha(ref / 'config.json')},
                                                          families={'homeFamilies': homes}))
            export = d / 'exports/series-a/ckpts/policy_weights/policy_epoch_3.pt'
            export.parent.mkdir(parents=True)
            export.write_bytes(b'weights')
            config = dict(reference=str(ref), referencePrereg=str(prior), bindings=str(bindings), exports=str(d / 'exports'),
                          settings=str(put(d / 'settings.json', {})), resources={}, producerCommit='c0ffee',
                          candidateRationale='synthetic', candidates=[dict(name='third', path=str(export))],
                          preexistingKnowledge='Synthetic: one aggregate known; no slot outcome read before sealing.')

            def write_run(out, name, *args):
                put(out / name / 'config.json', {'units': [{'unit': 'u000'}]})
                return {'units': [{'unit': 'u000'}]}
            with patch.object(screen.attempt, 'integrity', return_value=[]), \
                 patch.object(screen.attempt, 'write_run', side_effect=write_run):
                screen.prepare(put(d / 'screen.json', config | dict(out=str(d / 'out'))))
                self.assertEqual(screen.load(d / 'out/prereg.json')['preexistingKnowledge'],
                                 'Synthetic: one aggregate known; no slot outcome read before sealing.')
                del config['preexistingKnowledge']
                with self.assertRaises(KeyError):
                    screen.prepare(put(d / 'screen-2.json', config | dict(out=str(d / 'out-2'))))
            self.assertFalse((d / 'out-2/prereg.json').exists())

    def test_resource_gates(self):
        from types import SimpleNamespace
        fake = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=39 * 2**30),
                               cpu_percent=lambda **kw: 86, process_iter=lambda attrs: [])
        res = dict(minimumAvailableGiB=40, maximumCpuBusyPercent=85, priorityJobs=['synthetic'],
                   priorityProcessMarkers=[])
        with patch.dict(sys.modules, psutil=fake), patch.object(screen.attempt, 'tts_busy', return_value=['tts']):
            self.assertEqual(screen.gate(res)['reasons'], ['cpu', 'memory', 'tts'])

    @unittest.skipUnless(sys.platform == 'linux', 'native process group check on execution host')
    def test_owned_process_cleanup(self):
        proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        screen.stop_group(proc)
        self.assertIsNotNone(proc.returncode)


if __name__ == '__main__':
    unittest.main()
