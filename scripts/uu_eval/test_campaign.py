"""Campaign writer qualification uses synthetic hashes and never opens real panels."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from fractions import Fraction
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

from campaign import BINDINGS, Ledger, alpha, sha
import campaign

REAL_RULE = campaign.PROJECT / 'do/certification/campaign-rule.json'  # private; absent in a public clone
TORCH = importlib.util.find_spec('torch') is not None


class Reservations(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'attempts'
        self.history = self.root.parent/'historical-uses.json'
        self.history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1', uses=[])))
        self.rule = dict(schema='uu-certification-campaign-rule@1', status='QUALIFIED_CAMPAIGN',
                         familywiseAlpha=.05, canonicalLedger=dict(
                             path=str(self.root),
                             historicalUses=dict(path=str(self.history), sha256=sha(self.history)),
                             singleControllerBinding=hashlib.sha256(b'controller').hexdigest(),
                             ledgerProducer=sha(campaign.__file__)))
        self.bindings = {k: '1'*64 for k in BINDINGS}

    def ledger(self, controller='controller'):
        return Ledger(self.root, self.rule, controller)

    def test_unqualified_rule_holds_before_any_ledger_write(self):
        # Matters: a registered but unqualified rule must never write a reservation, whatever else it binds.
        rule = dict(self.rule, status='REGISTERED_RULE_ASSETS_AND_IMPLEMENTATION_UNQUALIFIED')
        with self.assertRaisesRegex(RuntimeError, 'CAMPAIGN_HOLD'):
            Ledger(self.root, rule, 'controller').reserve('heldout', 'a'*64, self.bindings)
        self.assertFalse(self.root.exists())

    @unittest.skipUnless(REAL_RULE.is_file(), 'private campaign rule not present in this checkout')
    def test_current_real_rule_holds_before_any_ledger_write(self):
        rule = json.loads(REAL_RULE.read_bytes())
        with self.assertRaisesRegex(RuntimeError, 'CAMPAIGN_HOLD'):
            Ledger(self.root, rule).reserve('heldout', 'a'*64, self.bindings)
        self.assertFalse(self.root.exists())

    def test_wrong_controller_cannot_create_or_consume(self):
        with self.assertRaisesRegex(RuntimeError, 'CAMPAIGN_HOLD'):
            self.ledger('other').reserve('heldout', 'a'*64, self.bindings)
        self.assertFalse(self.root.exists())

    def test_different_output_directory_cannot_reset_campaign(self):
        other = self.root.with_name('renamed-output')
        with self.assertRaisesRegex(RuntimeError, 'canonical ledger directory'):
            Ledger(other, self.rule, 'controller').reserve('heldout', 'a'*64, self.bindings)
        self.assertFalse(other.exists())

    def test_candidate_stage_is_deduplicated_across_bindings(self):
        self.ledger().reserve('dev', 'a'*64, self.bindings)
        with self.assertRaisesRegex(ValueError, 'already reserved'):
            self.ledger().reserve('dev', 'a'*64, {k:'2'*64 for k in BINDINGS})
        self.assertEqual(self.ledger().reserve('heldout', 'a'*64, self.bindings)['attemptIndex'], 1)

    def test_global_alpha_does_not_reset_for_another_candidate(self):
        a = self.ledger().reserve('heldout', 'a'*64, self.bindings)
        b = self.ledger().reserve('heldout', 'b'*64, {**self.bindings, 'modelWeights':'2'*64})
        self.assertEqual((a['alpha'], b['alpha']), ('1/40', '1/120'))
        self.assertEqual(sum((alpha(k) for k in range(1, 10001)), Fraction()),
                         Fraction(1,20)-Fraction(1,200020))

    def test_concurrent_duplicate_consumes_exactly_once(self):
        def attempt(_):
            try:
                self.ledger().reserve('heldout', 'a'*64, self.bindings)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(attempt, range(2))), 1)
        self.assertEqual(len(json.loads((self.root/'ledger.json').read_bytes())['reservations']), 1)

    def test_corrupt_history_is_not_reset(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        path = self.root/'ledger.json'
        data = json.loads(path.read_bytes());data['reservations'][0]['alpha']='1/20'
        path.write_text(json.dumps(data));before=path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'history malformed'):
            self.ledger().reserve('heldout', 'b'*64, self.bindings)
        self.assertEqual(path.read_bytes(), before)

    def test_incomplete_bindings_cannot_consume(self):
        with self.assertRaises(ValueError):
            self.ledger().reserve('heldout', 'a'*64, {})
        self.assertFalse(self.root.exists())

    def test_unknown_historical_stage_cannot_hide_an_alpha_allocation(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        path = self.root/'ledger.json';data=json.loads(path.read_bytes())
        data['reservations'][0]['stage']='unknown';path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'history malformed'):
            self.ledger().reserve('heldout', 'b'*64, self.bindings)

    def test_imported_legacy_uses_block_reuse_without_spending_future_alpha(self):
        self.history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1', uses=[
            dict(candidateSha256='a'*64, stage='heldout', receiptSha256='3'*64,
                 modelWeightsSha256='1'*64)])))
        self.rule['canonicalLedger']['historicalUses']['sha256']=sha(self.history)
        with self.assertRaisesRegex(ValueError, 'already reserved'):
            self.ledger().reserve('heldout', 'a'*64, self.bindings)
        row=self.ledger().reserve('heldout', 'b'*64, {**self.bindings, 'modelWeights':'2'*64})
        self.assertEqual((row['attemptIndex'],row['alpha']),(1,'1/40'))

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_reserialized_tensor_alias_cannot_reset_either_stage(self):
        import torch
        root=Path(self.temp.name)
        a,b=root/'epoch_1.pt',root/'epoch_2.pt'
        state={'actor':torch.tensor([[1.,2.],[3.,4.]]), 'counter':torch.tensor(7)}
        torch.save(state,a);torch.save(dict(reversed(list(state.items()))),b)
        first,second=campaign.model_weights(a),campaign.model_weights(b)
        self.assertNotEqual(first['checkpointSha256'],second['checkpointSha256'])
        self.assertEqual(first['modelWeightsSha256'],second['modelWeightsSha256'])
        bindings={**self.bindings,'modelWeights':first['modelWeightsSha256']}
        for stage in ['dev','heldout']:
            self.ledger().reserve(stage,first['checkpointSha256'],bindings)
            with self.assertRaisesRegex(ValueError,'already reserved'):
                self.ledger().reserve(stage,second['checkpointSha256'],bindings)
        state['actor'][0,0]+=1;torch.save(state,b)
        changed=campaign.model_weights(b)['modelWeightsSha256']
        self.assertNotEqual(changed,first['modelWeightsSha256'])
        state['actor']=state['actor'].double();torch.save(state,b)
        self.assertNotEqual(campaign.model_weights(b)['modelWeightsSha256'],changed)

    def test_same_file_cannot_declare_different_tensor_identity(self):
        self.ledger().reserve('dev','a'*64,self.bindings)
        with self.assertRaisesRegex(ValueError,'tensor identity changed'):
            self.ledger().reserve('heldout','a'*64,{**self.bindings,'modelWeights':'2'*64})

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_ensemble_renames_and_reserialization_preserve_identity(self):
        import torch
        root=Path(self.temp.name);manifests=[]
        for alias in ['first','renamed']:
            rows=[]
            for i in range(3):
                p=root/f'{alias}-{i}.pt';torch.save({'actor':torch.tensor([float(i)])},p)
                rows.append(dict(name=f'{alias}-{i}',path=str(p),epoch=i,sha256=sha(p)))
            p=root/(alias+'.json');p.write_text(json.dumps(rows));manifests.append(p)
        identities=[campaign.policy_identity('ensemble',p,sha(p)) for p in manifests]
        self.assertNotEqual(identities[0]['checkpointSha256'],identities[1]['checkpointSha256'])
        self.assertEqual(identities[0]['modelWeightsSha256'],identities[1]['modelWeightsSha256'])
        rows[2]=rows[0];p.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError,'distinct tensor identities'):
            campaign.policy_identity('ensemble',p,sha(p))

    def members(self, prefix, count, values=None):
        import torch
        rows=[]
        for i in range(count):
            p=Path(self.temp.name)/f'{prefix}-{i}.pt'
            torch.save({'actor':torch.tensor([float(i if values is None else values[i])])},p)
            rows.append(dict(name=f'{prefix}-{i}',path=str(p),epoch=i,sha256=sha(p)))
        return rows

    def manifest(self, name, body):
        p=Path(self.temp.name)/name;p.write_text(json.dumps(body));return p

    def identity(self, path):
        return campaign.policy_identity('ensemble',path,sha(path))

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_mixture_identity_survives_reorder_rename_and_reserialization_but_binds_rule(self):
        # A two-member arithmetic mixture is one policy however its manifest is spelled; spelling must not reset use.
        rule='equal-weight-arithmetic-probability-mean@1'
        mix=lambda rows:dict(schema='uu-policy-mixture@1',combination=rule,members=rows)
        first=self.members('a',2);second=self.members('b',2)  # same tensors, new files and names
        one=self.identity(self.manifest('one.json',mix(first)))
        two=self.identity(self.manifest('two.json',mix(second[::-1])))
        self.assertNotEqual(one['checkpointSha256'],two['checkpointSha256'])
        self.assertEqual(one['modelWeightsSha256'],two['modelWeightsSha256'])
        self.assertEqual((one['method'],one['combination']),('uu-policy-mixture@1',rule))
        bindings={**self.bindings,'modelWeights':one['modelWeightsSha256']}
        self.ledger().reserve('dev',one['checkpointSha256'],bindings)
        with self.assertRaisesRegex(ValueError,'already reserved'):
            self.ledger().reserve('dev',two['checkpointSha256'],bindings)
        # The rule is part of the policy: the same three members under E3's log-mean and the arithmetic mean differ.
        three=self.members('c',3)
        legacy=self.identity(self.manifest('legacy.json',three))
        arithmetic=self.identity(self.manifest('arith.json',mix(three)))
        self.assertNotEqual(legacy['modelWeightsSha256'],arithmetic['modelWeightsSha256'])
        # Different member values are a different policy.
        changed=self.identity(self.manifest('changed.json',mix(self.members('d',2,[0,5]))))
        self.assertNotEqual(changed['modelWeightsSha256'],one['modelWeightsSha256'])
        refused={'unknown or E3 rule in the new form':dict(mix(first),combination='equal-weight-log-mean@1'),
                 'one member':mix(first[:1]),'duplicate member':mix([first[0],second[0]]),
                 'two-member legacy list':first,'extra key':dict(mix(first),weights=[.5,.5]),
                 'unknown schema':dict(mix(first),schema='uu-policy-mixture@2')}
        for label,body in refused.items():
            with self.subTest(label),self.assertRaises(ValueError):
                self.identity(self.manifest(label.replace(' ','-')+'.json',body))

    @unittest.skipUnless(TORCH, 'needs torch')
    def test_legacy_e3_identity_keeps_its_digest_and_reordering_cannot_reset_use(self):
        rows=self.members('e',3)
        original=self.identity(self.manifest('e3.json',rows))
        weights=sorted(m['modelWeightsSha256'] for m in original['members'])
        expected=hashlib.sha256(b'uu-equal-probability-ensemble@1\0'+json.dumps(weights,separators=(',',':')).encode())
        self.assertEqual(original['modelWeightsSha256'],expected.hexdigest())
        reordered=self.identity(self.manifest('e3-reordered.json',[rows[2],rows[0],rows[1]]))
        self.assertEqual(reordered['modelWeightsSha256'],original['modelWeightsSha256'])
        bindings={**self.bindings,'modelWeights':original['modelWeightsSha256']}
        self.ledger().reserve('heldout',original['checkpointSha256'],bindings)
        with self.assertRaisesRegex(ValueError,'already reserved'):
            self.ledger().reserve('heldout',reordered['checkpointSha256'],bindings)

    def test_recorded_ensemble_history_matches_the_sorted_legacy_digest(self):
        # Sorting members must not change any imported identity, or a historical ensemble could be re-reserved.
        history=campaign.PROJECT/'do/certification/historical-uses-with-tensors.json'  # private; absent publicly
        if not history.exists():self.skipTest('private history absent')
        audits=json.loads(history.read_bytes())['modelIdentityCandidateAudits'].values()
        ensembles=[a for a in audits if 'members' in a]
        self.assertTrue(ensembles)
        for audit in ensembles:
            weights=sorted(m['modelWeightsSha256'] for m in audit['members'])
            digest=hashlib.sha256(audit['method'].encode()+b'\0'+json.dumps(weights,separators=(',',':')).encode())
            self.assertEqual(digest.hexdigest(),audit['modelWeightsSha256'])

    def test_history_missing_tensor_identity_holds_before_any_write(self):
        self.history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1',uses=[
            dict(candidateSha256='a'*64,stage='heldout',receiptSha256='3'*64)])))
        self.rule['canonicalLedger']['historicalUses']['sha256']=sha(self.history)
        with self.assertRaises(ValueError):self.ledger().reserve('heldout','b'*64,self.bindings)
        self.assertFalse(self.root.exists())

    def test_historical_tensor_alias_blocks_a_new_file_hash(self):
        self.history.write_text(json.dumps(dict(schema='uu-certification-historical-uses@1',uses=[
            dict(candidateSha256='a'*64,stage='heldout',receiptSha256='3'*64,
                 modelWeightsSha256=self.bindings['modelWeights'])])))
        self.rule['canonicalLedger']['historicalUses']['sha256']=sha(self.history)
        with self.assertRaisesRegex(ValueError,'already reserved'):
            self.ledger().reserve('heldout','b'*64,self.bindings)
        self.assertFalse((self.root/'ledger.json').exists())

    def test_exposure_and_terminal_receipts_are_once_only_and_never_refund(self):
        for candidate, outcome in zip('abcd', ('completed', 'failed', 'censored', 'withdrawn')):
            bindings = {**self.bindings, 'modelWeights': candidate*64}
            reserved = self.ledger().reserve('heldout', candidate*64, bindings)
            self.ledger().record('heldout', candidate*64, 'exposed', 'e'*64)
            self.ledger().record('heldout', candidate*64, outcome, 'f'*64)
            before = (self.root/'ledger.json').read_bytes()
            for event in ('exposed', 'completed', 'withdrawn'):
                with self.assertRaisesRegex(ValueError, 'already recorded'):
                    self.ledger().record('heldout', candidate*64, event, '0'*64)
            with self.assertRaisesRegex(ValueError, 'already reserved'):
                self.ledger().reserve('heldout', candidate*64, bindings)
            self.assertEqual((self.root/'ledger.json').read_bytes(), before)
            self.assertEqual(reserved['attemptIndex'], 'abcd'.index(candidate)+1)
        rows = json.loads(before)['reservations']
        self.assertEqual([r['alpha'] for r in rows], ['1/40', '1/120', '1/240', '1/400'])
        self.assertTrue(all([e['evidenceSha256'] for e in r['events']] == ['e'*64, 'f'*64] for r in rows))

    def test_unstarted_withdrawal_is_terminal_without_exposure(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        self.ledger().record('heldout', 'a'*64, 'withdrawn', 'e'*64)
        with self.assertRaisesRegex(ValueError, 'already recorded'):
            self.ledger().record('heldout', 'a'*64, 'exposed', 'f'*64)
        row = self.ledger().reserve('heldout', 'b'*64, {**self.bindings, 'modelWeights':'2'*64})
        self.assertEqual((row['attemptIndex'], row['alpha']), (2, '1/120'))

    def test_no_outcome_before_exposure_and_no_unreserved_or_unqualified_events(self):
        with self.assertRaisesRegex(ValueError, 'prior reservation'):
            self.ledger().record('dev', 'a'*64, 'exposed', 'e'*64)
        self.ledger().reserve('dev', 'a'*64, self.bindings)
        before = (self.root/'ledger.json').read_bytes()
        for event in ('completed', 'failed', 'censored'):
            with self.assertRaisesRegex(ValueError, 'Exposure must be recorded'):
                self.ledger().record('dev', 'a'*64, event, 'e'*64)
        with self.assertRaises(ValueError):
            self.ledger().record('dev', 'a'*64, 'exposed', '')
        with self.assertRaisesRegex(RuntimeError, 'CAMPAIGN_HOLD'):
            self.ledger('other').record('dev', 'a'*64, 'exposed', 'e'*64)
        self.assertEqual((self.root/'ledger.json').read_bytes(), before)

    def test_concurrent_exposure_commits_exactly_once(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        def expose(_):
            try:
                self.ledger().record('heldout', 'a'*64, 'exposed', 'e'*64)
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(expose, range(2))), 1)
        self.assertEqual(len(json.loads((self.root/'ledger.json').read_bytes())['reservations'][0]['events']), 1)

    def test_failed_atomic_exposure_write_keeps_reservation_unexposed(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        path = self.root/'ledger.json'; before = path.read_bytes()
        with patch.object(Path, 'replace', side_effect=OSError('injected write failure')):
            with self.assertRaisesRegex(OSError, 'injected write failure'):
                self.ledger().record('heldout', 'a'*64, 'exposed', 'e'*64)
        self.assertEqual(path.read_bytes(), before)

    def test_corrupt_exposure_history_refuses_new_events_and_reservations(self):
        self.ledger().reserve('heldout', 'a'*64, self.bindings)
        path = self.root/'ledger.json'; data = json.loads(path.read_bytes())
        data['reservations'][0]['events'] = [dict(event='completed', evidenceSha256='e'*64, recordedUnix=1)]
        path.write_text(json.dumps(data)); before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, 'exposure history malformed'):
            self.ledger().record('heldout', 'a'*64, 'exposed', 'e'*64)
        with self.assertRaisesRegex(ValueError, 'exposure history malformed'):
            self.ledger().reserve('heldout', 'b'*64, {**self.bindings, 'modelWeights':'2'*64})
        self.assertEqual(path.read_bytes(), before)

    def test_cli_reserves_records_and_refuses_replacement_in_an_isolated_campaign(self):
        import platform
        project = self.root.parent/'project'
        directory = project/'do/certification'; directory.mkdir(parents=True)
        self.root = directory/'attempts'
        history = directory/'historical-uses.json'; history.write_bytes(self.history.read_bytes())
        self.rule['canonicalLedger'].update(path=str(self.root),
            historicalUses=dict(path=str(history), sha256=sha(history)),
            singleControllerBinding=hashlib.sha256(platform.node().encode()).hexdigest())
        (directory/'campaign-rule.json').write_text(json.dumps(self.rule))
        bindings = project/'bindings.json'; bindings.write_text(json.dumps(self.bindings))
        def run(*args):
            with patch.object(campaign, 'PROJECT', project), patch.object(sys, 'argv', [
                    'campaign.py', '--stage', 'heldout', '--candidate-sha256', 'a'*64, *args]), redirect_stdout(io.StringIO()):
                campaign.main()
        run('--bindings', str(bindings))
        run('--record', 'exposed', '--evidence-sha256', 'e'*64)
        run('--record', 'failed', '--evidence-sha256', 'f'*64)
        before = (self.root/'ledger.json').read_bytes()
        with self.assertRaisesRegex(ValueError, 'already recorded'):
            run('--record', 'completed', '--evidence-sha256', '0'*64)
        self.assertEqual((self.root/'ledger.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
