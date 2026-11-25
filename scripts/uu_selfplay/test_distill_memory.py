"""The admitted memory gap must reach both the dispatcher and its outer supervisor."""
import json
from pathlib import Path
import tempfile
import sys
import distill
import unittest
from unittest.mock import patch, MagicMock

import attempt
import distill_resume as resume
import distill_headroom as headroom
import ensemble_v2b as adapter


class MemoryFloorTests(unittest.TestCase):
    def test_supervisor_uses_emergency_floor_and_preserves_stop_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            resources = {'stopBelowAvailableGiB': 30}
            with patch.object(resume.psutil, 'virtual_memory', return_value=MagicMock(available=35*2**30)):
                self.assertEqual(resume.stop_reasons(out, out, float('inf'), resources), [])
                self.assertEqual(resume.stop_reasons(out, out, 0, resources), ['deadline'])
                (out/'STOP').touch()
                self.assertEqual(resume.stop_reasons(out, out, float('inf'), resources), ['stop_event'])
                (out/'STOP').unlink()
            with patch.object(resume.psutil, 'virtual_memory', return_value=MagicMock(available=29*2**30)):
                self.assertEqual(resume.stop_reasons(out, out, float('inf'), resources), ['memory_below_30GiB'])

    def test_controller_passes_override_without_lowering_admission(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp); (out/'recovery').mkdir()
            resume.dump(out/'recovery/amendment.json', {'bindings': {}, 'resources': {'minimumAvailableGiB':40,'stopBelowAvailableGiB':40}})
            def main():
                return attempt.run_unit('run', 'cfg', 'unit', 0, 'stop')
            with patch.object(headroom, 'install', return_value={'stopBelowAvailableGiB':30}), \
                 patch.object(attempt, 'main', side_effect=main), patch.object(attempt, 'run_unit'), \
                 patch.object(adapter, 'dispatch_unit', return_value=0) as dispatch, \
                 patch.object(resume.sys, 'argv', []):
                self.assertEqual(resume.controller(out,out),0)
            self.assertEqual(dispatch.call_args.args[-1], {'minimumAvailableGiB':40,'stopBelowAvailableGiB':30})

    def test_running_unit_drains_at_35_but_stops_at_29(self):
        for available, expected in [(35,'COMPLETE'),(29,'FAILED_RETAINED')]:
            with self.subTest(available=available), tempfile.TemporaryDirectory() as temp:
                run=Path(temp);(run/'units').mkdir()
                proc=MagicMock(pid=12345);proc.poll.side_effect=[None,0];proc.returncode=0
                with patch.object(adapter,'admission',return_value={'allowed':True}), \
                     patch.object(adapter.time,'sleep'), patch.object(adapter.subprocess,'Popen',return_value=proc), \
                     patch.object(attempt,'unit_command',return_value=['fixture']), \
                     patch.object(attempt,'available_gib',return_value=available), \
                     patch.object(adapter.v2,'stop_group') as stop:
                    result=adapter.dispatch_unit(run,{'nativeRoot':str(run),'environment':{}}, {'unit':'u1','games':1},0,
                        MagicMock(is_set=lambda:False),{'noNewStartsAfter':'2099-01-01T00:00:00-05:00','stopBelowAvailableGiB':30})
                self.assertEqual(result['phase'],expected)
                self.assertEqual(stop.called,available<30)

    def test_amendment_chain_installs_only_bound_approved_override(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();out=root/'out';recovery=out/'recovery';recovery.mkdir(parents=True)   # distill_resume passes resolved paths
            producer=root/'producer.py';producer.write_text('fixture producer')
            helper=recovery/'attempt_qualify.py';helper.write_text('FROZEN=True\n')
            entry={'originalPath':'scripts/uu_eval/attempt_qualify.py','path':str(helper.relative_to(root)),'sha256':resume.sha(helper)}
            resume.dump(out/'execution-seal.json',{'bindings':[{'path':entry['originalPath'],'sha256':entry['sha256']}]})
            old=adapter.admission;self.addCleanup(setattr,adapter,'admission',old)
            def seal(name,override):
                path=recovery/name
                resume.dump(path,{'schema':'uu-distillation-resource-amendment@1','bindings':{'producer.py':resume.sha(producer)},'resourceOverrides':override,'frozenHelper':entry})
                path.with_suffix('.sha256').write_text(resume.sha(path)+'\n')
            seal('resource-amendment.json',{})
            seal('memory-amendment.json',{'stopBelowAvailableGiB':30})
            with patch.object(headroom,'__file__',str(producer)), patch.object(distill,'bound',distill.bound), patch.dict(sys.modules):
                sys.modules.pop('attempt_qualify',None)
                self.assertEqual(headroom.install(out,root),{'stopBelowAvailableGiB':30})
                self.assertIs(adapter.admission,headroom.admission)
                self.assertEqual(Path(sys.modules['attempt_qualify'].__file__),helper)
                self.assertEqual(distill.bound(root,{'path':entry['originalPath'],'sha256':entry['sha256']}),helper)
                seal('memory-amendment.json',{'minimumAvailableGiB':30})
                with self.assertRaisesRegex(ValueError,'Only the 30 GiB emergency stop floor'):
                    headroom.install(out,root)
                seal('memory-amendment.json',{'stopBelowAvailableGiB':30})
                helper.write_text('drift')
                with self.assertRaisesRegex(ValueError,'original execution seal'):
                    headroom.install(out,root)
                helper.write_text('FROZEN=True\n')
                producer.write_text('drift')
                with self.assertRaisesRegex(ValueError,'binding drift'):
                    headroom.install(out,root)


if __name__=='__main__':
    unittest.main()
