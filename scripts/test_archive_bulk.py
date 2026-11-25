"""Deletion guards exercise the selected archiver; no real host is contacted."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import archive_bulk


class DeletionGuards(unittest.TestCase):
    def exercise(self, deduplication):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); scope = root/'closed'; scope.mkdir()
            source = scope/'weights.bin'
            with source.open('wb') as stream:
                stream.truncate(51*2**20)
            digest = archive_bulk.sha(source); stat = source.stat()
            job = dict(schema='closed-bulk-archive@1', root=str(root), scopes=['closed'],
                       protectedPaths=[], hashes={}, out=str(root/'result'),
                       stopByUnix=time.time()+60, destinationHost='archive-host',
                       destinationRoot='/archive', files=[dict(path='closed/weights.bin',
                           bytes=stat.st_size, mtimeNs=stat.st_mtime_ns)])
            if deduplication:
                job['deduplicateObjects'] = {digest:'/archive/known-object'}
            config = root/'job.json'; config.write_text(json.dumps(job))
            replies = [SimpleNamespace(stdout=json.dumps(dict(
                sha256=None if deduplication else 'f'*64, freeBytes=10**12, totalBytes=2*10**12)))]
            if deduplication:
                replies.append(subprocess.CalledProcessError(1, ['ssh'], stderr='object SHA mismatch'))
            with patch.object(sys, 'argv', ['archive', '--job', str(config)]), \
                    patch.object(archive_bulk.subprocess, 'run', side_effect=replies) as remote:
                with self.assertRaises((ValueError, subprocess.CalledProcessError)):
                    archive_bulk.main()
            self.assertTrue(source.exists())
            self.assertTrue(all(call.args[0][0]=='ssh' for call in remote.call_args_list))
            report = json.loads((root/'result/status.json').read_bytes())
            self.assertEqual(report['phase'], 'FAILED_OR_UNKNOWN_RETAINED')
            self.assertEqual(report['deletedBytes'], 0)

    def test_destination_collision_prevents_copy_and_unlink(self):
        self.exercise(False)

    def test_changed_deduplication_object_prevents_unlink(self):
        self.exercise(True)


class WithinJobDeduplication(unittest.TestCase):
    def test_identical_files_cross_the_network_once(self):
        # Closed eval dirs repeat byte-identical baseline envelopes across runs; sending each copy again
        # doubles transfer time and archive space for no extra evidence.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); scope = root/'closed'; scope.mkdir()
            rows = []
            for name in ('a.jsonl', 'b.jsonl'):
                with (scope/name).open('wb') as stream:
                    stream.truncate(51*2**20)
                stat = (scope/name).stat()
                rows.append(dict(path='closed/'+name, bytes=stat.st_size, mtimeNs=stat.st_mtime_ns))
            digest = archive_bulk.sha(scope/'a.jsonl')
            job = dict(schema='closed-bulk-archive@1', root=str(root), scopes=['closed'], protectedPaths=[],
                       hashes={}, out=str(root/'result'), stopByUnix=time.time()+60,
                       destinationHost='archive-host', destinationRoot='/archive', files=rows)
            config = root/'job.json'; config.write_text(json.dumps(job))
            reply = lambda **fields: SimpleNamespace(stdout=json.dumps(fields))
            space = dict(freeBytes=10**12, totalBytes=2*10**12)
            replies = [reply(sha256=None, **space), reply(), reply(), reply(sha256=digest),  # a: probe, part, scp, proof
                       reply(sha256=None, **space), reply(sha256=digest)]                  # b: probe, link proof
            with patch.object(sys, 'argv', ['archive', '--job', str(config)]), \
                    patch.object(archive_bulk.subprocess, 'run', side_effect=replies) as remote:
                archive_bulk.main()
            commands = [call.args[0][0] for call in remote.call_args_list]
            self.assertEqual(commands.count('scp'), 1)
            link = remote.call_args_list[-1].kwargs['input']
            self.assertIn("os.link(source,target)", link)
            self.assertIn("'/archive/closed/a.jsonl'", link)
            self.assertIn("'/archive/closed/b.jsonl'", link)
            report = json.loads((root/'result/status.json').read_bytes())
            self.assertEqual(report['phase'], 'COMPLETED')
            self.assertEqual(report['deletedBytes'], 2*51*2**20)
            self.assertFalse((scope/'a.jsonl').exists() or (scope/'b.jsonl').exists())


if __name__ == '__main__':
    unittest.main()
