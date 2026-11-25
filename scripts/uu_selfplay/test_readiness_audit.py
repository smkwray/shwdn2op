"""Synthetic fail-closed census and zero-data dry-run tests."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from readiness_audit import Census, digest, read_bound, validate_plan, verify_block, verify_start


class ReadinessTests(unittest.TestCase):
    def slot(self):
        return dict(id='slot-1', split='train', learnerSeat='p1', opponentGroup='e34',
                    families=dict(p1='family-a', p2='family-b'))

    def plan(self):
        return dict(trainingEnabled=False,
                    data=dict(minimumEligiblePOVs=200000, minimumEligibleBattles=100000,
                              maximumMeanPOVPasses=4, oldPrefixEligible=False),
                    recipe=dict(microbatch=16, gradientAccumulation=3, effectiveBatch=48,
                                updates=16000, epochs=16, stepsPerEpoch=1000,
                                criticWarmupIncludedInUpdates=True, criticWarmupUpdates=1000,
                                actorRampUpdates=1000, maxLearningRate=3e-5,
                                firstActorLearningRate=3e-8, behaviorCloningCoefficient=0,
                                teacherTargets=False, checkpointUpdates=list(range(1000,16001,1000))),
                    arms=dict(order=['clean','selected'], matchedDataOrderSeedBackend=True),
                    requiredBindings=dict(manifest=None), gates=[dict(id='data',status='BLOCKED')])

    def test_hash_binding_and_unique_block(self):
        slots = [self.slot()]
        report = dict(pass_=True, qualificationOnly=False, games=1,
                      slotsSha256=digest((json.dumps(slots,separators=(',',':'))+'\r\n').encode()),
                      throughput=dict(startedGames=1,completed=1,failed=0,censored=0))
        report['pass'] = report.pop('pass_')
        self.assertEqual(verify_block(report,slots,'\r\n'),['slot-1'])
        with self.assertRaises(ValueError):verify_block(report,slots)
        slots[0]['opponentGroup'] = 'self'
        with self.assertRaises(ValueError):verify_block(report,slots,'\r\n')

    def test_closed_cpu_schema_and_failures(self):
        slots=[self.slot()]
        report=dict(phase='RAW_BLOCK_COMPLETE_ADMISSION_PENDING', trainingEligible=False,
                    optimizerStarted=False, games=1,
                    slotsSha256=digest((json.dumps(slots,separators=(',',':'))+'\n').encode()),
                    throughput=dict(startedGames=1,completed=1,failed=0,censored=0))
        report['pass']=True
        self.assertEqual(verify_block(report,slots),['slot-1'])
        for key in ['failed','censored']:
            changed=copy.deepcopy(report);changed['throughput'][key]=1
            with self.assertRaises(ValueError):verify_block(changed,slots)
        report['phase']='RUNNING'
        with self.assertRaises(ValueError):verify_block(report,slots)

    def test_start_binding_rejects_seed_family_and_actor_drift(self):
        import hashlib
        slot=self.slot();slot.update(policySeed=123,models=dict(p1='learner',p2='reference'))
        b=hashlib.sha256(b'123').digest()
        row=dict(id=slot['id'],slot=slot,policySeed=123,seed=[int.from_bytes(b[i:i+2],'big') for i in (0,2,4,6)],
                 families=slot['families'],actors=dict(p1=dict(name='learner'),p2=dict(name='reference')))
        verify_start(row,slot)
        for key,value in [('seed',[0,0,0,0]),('families',dict(p1='wrong',p2='family-b')),
                          ('actors',dict(p1=dict(name='reference'),p2=dict(name='learner')))]:
            changed=copy.deepcopy(row);changed[key]=value
            with self.assertRaises(ValueError):verify_start(changed,slot)

    def test_census_deduplicates_but_rejects_conflicts(self):
        census = Census([self.slot()])
        census.add('slot-1','worker-a','complete','a')
        census.add('slot-1','worker-a','complete','b')
        self.assertEqual(census.summary()['byDevice']['worker-a']['raw_train'],1)
        self.assertEqual(len(census.summary()['quotaCells']),2)
        for device,state in [('worker-b','complete'),('worker-a','failed')]:
            with self.assertRaises(ValueError):census.add('slot-1',device,state,'c')
        with self.assertRaises(ValueError):census.add('missing','worker-a','complete','a')

    def test_unknown_does_not_become_raw(self):
        census = Census([self.slot()])
        census.add('slot-1','worker-a','unknown','receipt')
        self.assertNotIn('raw_train',census.summary()['byDevice']['worker-a'])

    def test_receipt_sha_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'receipt.json';path.write_text('{}')
            self.assertEqual(read_bound(path,digest(b'{}')), {})
            path.write_text('{"changed":true}')
            with self.assertRaises(ValueError):read_bound(path,digest(b'{}'))

    def test_dry_run_never_reads_data(self):
        with patch.object(Path,'read_bytes',side_effect=AssertionError('Data read')):
            result=validate_plan(self.plan())
        self.assertEqual(result['productionAdmission'],'BLOCKED')
        self.assertEqual(result['meanPOVPassesAtMinimum'],3.84)
        self.assertEqual(result['optimizerSteps'],0)

    def test_bad_budget_warmup_and_admission_rejected(self):
        for section,key,value in [('recipe','updates',17000),('recipe','criticWarmupIncludedInUpdates',False),
                                  ('recipe','firstActorLearningRate',3e-5),('data','oldPrefixEligible',True)]:
            plan=self.plan();plan[section][key]=value
            with self.assertRaises(ValueError):validate_plan(plan)
        plan=self.plan();plan['trainingEnabled']=True
        with self.assertRaises(ValueError):validate_plan(plan)


if __name__=='__main__':unittest.main()
