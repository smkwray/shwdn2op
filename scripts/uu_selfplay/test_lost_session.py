import fnmatch
import inspect
import unittest

import lost_session as ls

LABEL = 'production-0250'
NATIVE = 'C:/work/native'
GUARD = 'native_guard_v4.py'


def cmdline(guard=GUARD, label=LABEL):
    return f'"C:/py/python.exe" -X utf8 "{NATIVE}/{guard}" --job "{NATIVE}/{label}-job.json"'


def like(pattern_command):
    return pattern_command.split("-like '", 2)[2].split("'", 1)[0]


class Remote:
    """The remote host as the controller sees it: the guard process `running` is alive for `alive` probes, then gone;
    `receipt` is what its guard file says. Every call is logged in order, so a receipt read while alive is visible."""
    def __init__(self, alive=0, receipt=None, running=cmdline()):
        self.alive, self.receipt, self.running, self.log, self.t = alive, receipt, running, [], 0.0

    def ssh(self, command, timeout=45):
        live = self.alive > 0;self.alive -= 1
        matched = live and fnmatch.fnmatchcase(self.running, like(command))
        self.log.append(('probe', 'alive' if matched else 'gone'));return 'alive' if matched else 'gone'

    def read(self, name):
        self.log.append(('read', name, self.alive > 0));return dict(self.receipt)

    def clock(self):
        self.t += 1;return self.t

    def outcome(self, code, guard_file=GUARD, **kw):
        return ls.native_outcome(LABEL, code, guard_file=guard_file, ssh=self.ssh, read=self.read, sleep=lambda s: None,
                                 clock=self.clock, **kw)


CLEAN = dict(phase='COMPLETED', ownedProcessesAfter=0, survivingContainers=[])


class LostSession(unittest.TestCase):
    def test_probe_follows_the_configured_guard_file_and_this_stage_only(self):
        # Why: a probe for a fixed guard name ('native_guard.py') while native_guard_v4.py ran saw no live guard, so the
        # controller read a receipt mid-run. The guard name must come from the configuration, with no default.
        self.assertIs(inspect.signature(ls.native_outcome).parameters['guard_file'].default, inspect.Parameter.empty)
        pattern = like(ls.guard_probe(GUARD, LABEL))
        self.assertTrue(fnmatch.fnmatchcase(cmdline(), pattern), pattern)
        self.assertTrue(fnmatch.fnmatchcase(cmdline().replace('/', '\\'), pattern), 'Windows separators')
        self.assertFalse(fnmatch.fnmatchcase(cmdline(label='production-0251'), pattern), 'another stage')
        self.assertFalse(fnmatch.fnmatchcase(cmdline(label='x-production-0250'), pattern), 'a label suffix')
        self.assertFalse(fnmatch.fnmatchcase(cmdline(), like(ls.guard_probe('native_guard.py', LABEL))),
                         'a probe for another guard file name does not see this guard')
        r = Remote(alive=2, receipt=CLEAN)
        self.assertEqual(r.outcome(255)[0::2], (True, True))
        self.assertEqual([e[1] for e in r.log if e[0] == 'probe'], ['alive', 'alive', 'gone'])

    def test_lost_session_waits_while_the_guard_lives_and_reads_only_after(self):
        r = Remote(alive=3, receipt=CLEAN);waits = []
        lost, guard, clean = r.outcome(255, on_wait=waits.append)
        self.assertEqual((lost, guard, clean), (True, CLEAN, True))
        self.assertEqual([e[1] for e in r.log if e[0] == 'probe'], ['alive'] * 3 + ['gone'])
        self.assertEqual(waits, [LABEL] * 3)
        self.assertEqual(r.log[-1][0], 'read');self.assertFalse(any(e[0] == 'read' for e in r.log[:-1]))

    def test_running_or_unclean_receipt_after_a_lost_session_is_not_clean(self):
        for receipt in (dict(phase='RUNNING', ownedProcessesAfter=None, survivingContainers=None),
                        dict(CLEAN, ownedProcessesAfter=2), dict(CLEAN, survivingContainers=['job']),
                        dict(CLEAN, phase='FAILED_RETAINED')):
            self.assertFalse(Remote(alive=1, receipt=receipt).outcome(255)[2], receipt)

    def test_guard_that_never_exits_raises_before_any_read(self):
        r = Remote(alive=10 ** 9, receipt=CLEAN)
        with self.assertRaises(TimeoutError):
            r.outcome(255, limit=50)
        self.assertFalse(any(e[0] == 'read' for e in r.log))

    def test_unreachable_host_is_never_taken_as_gone(self):
        calls = []

        def down(command, timeout=45):
            calls.append(command);raise ls.subprocess.TimeoutExpired('ssh', timeout)
        with self.assertRaises(TimeoutError):
            ls.wait_exit(LABEL, guard_file=GUARD, ssh=down, limit=5, sleep=lambda s: None, clock=Remote().clock)
        self.assertEqual(len(calls), 4)

    def test_normal_and_failed_exit_codes(self):
        r = Remote(receipt=CLEAN);self.assertEqual(r.outcome(0), (False, CLEAN, True))
        self.assertFalse(any(e[0] == 'probe' for e in r.log), 'rc 0 needs no probe')
        self.assertFalse(Remote(receipt=CLEAN).outcome(1)[2], 'rc 1 is a failed stage, not a lost session')

    def test_wildcards_and_quotes_in_names_are_refused(self):
        # Why: a name holding a -like wildcard or a quote would widen the match or break the command, and a probe that
        # matches nothing reports a live guard as gone.
        for guard, label in (('native_guard*.py', LABEL), (GUARD, "x' }) { 'gone"), (GUARD, 'p[0]'), ('', LABEL)):
            with self.assertRaises(ValueError):
                ls.guard_probe(guard, label)


if __name__ == '__main__':
    unittest.main()
