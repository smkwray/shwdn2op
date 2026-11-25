"""Concurrent telemetry failure stays explicit and cannot fabricate completion."""
import json
from types import SimpleNamespace
import unittest
from batch_collect import read_shard_statistics, replace_with_retry


class Statistics(unittest.TestCase):
    def test_locked_partial_missing_then_complete(self):
        previous=dict(startedGames=3,completed=2,failed=0,censored=0)
        for error in (PermissionError(),FileNotFoundError(),json.JSONDecodeError('partial','{',1)):
            def read():raise error
            value,status=read_shard_statistics(SimpleNamespace(read_text=read),previous)
            self.assertIs(value,previous);self.assertEqual(status,type(error).__name__)
        final={**previous,'completed':3}
        self.assertEqual(read_shard_statistics(SimpleNamespace(read_text=lambda:json.dumps(final)),previous),(final,None))
        with self.assertRaisesRegex(ValueError,'Malformed'):
            read_shard_statistics(SimpleNamespace(read_text=lambda:'{}'),previous)


class ThroughputReplace(unittest.TestCase):
    """The parent's own throughput write must not kill a healthy stage when a reader holds the file."""
    def target(self,failures):
        calls=[]
        def replace(_):
            calls.append(1)
            if len(calls)<=failures:raise PermissionError(13,'Access is denied')
        return SimpleNamespace(replace=replace),calls

    def test_transient_lock_is_retried_until_the_replace_lands(self):
        source,calls=self.target(3);waits=[]
        self.assertEqual(replace_with_retry(source,'throughput.json',sleep=waits.append),4)
        self.assertEqual(len(calls),4);self.assertEqual(len(waits),3)

    def test_a_lock_that_never_clears_still_fails_loudly(self):
        source,calls=self.target(99)
        with self.assertRaises(PermissionError):replace_with_retry(source,'throughput.json',tries=5,sleep=lambda _:None)
        self.assertEqual(len(calls),5)

    def test_other_errors_are_not_retried(self):
        def replace(_):raise FileNotFoundError('throughput.tmp')
        with self.assertRaises(FileNotFoundError):replace_with_retry(SimpleNamespace(replace=replace),'throughput.json',sleep=lambda _:self.fail('retried'))


if __name__=='__main__':unittest.main()
