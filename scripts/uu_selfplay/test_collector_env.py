"""Collector stage records must never hold a secret, and the collector must not inherit one.

A stage plan once copied the launching user's whole environment, so every sealed job file carried
an API key in plain text. These tests pin the replacement: the recorded environment is a fixed
allowlist, the collector process gets only that plus OS basics, and a writer refuses any record that
contains a secret-like variable's value.
"""
import json
import unittest

import collector_env as ce

FAKE_SECRET = 'nvapi-test-0123456789abcdef'
SESSION = {'SystemRoot': 'C:/Windows', 'TEMP': 'C:/tmp', 'PATH': 'C:/session/bin', 'USERNAME': 'someone',
           'NVIDIA_API_KEY': FAKE_SECRET, 'GH_TOKEN': 'ghp_test_0123456789', 'AWS_SECRET_ACCESS_KEY': 'abcdefgh12345678',
           'SSH_CONNECTION': '192.0.2.1 22 198.51.100.2 22'}
PLAN = dict(SESSION, **{k: f'value-{k}' for k in ce.STAGE_VARS})


def job_text(plan_env, environ):
    job = dict(argv=['python', 'stage.py'], env=ce.stage_env(plan_env))
    return ce.assert_no_secret_values(json.dumps(job), environ)


class StageRecord(unittest.TestCase):
    def test_plan_copied_from_full_session_records_no_secret(self):
        text = job_text(PLAN, SESSION)
        self.assertNotIn(FAKE_SECRET, text)
        self.assertEqual(sorted(json.loads(text)['env']), sorted(ce.STAGE_VARS))
        for name in ('NVIDIA_API_KEY', 'GH_TOKEN', 'AWS_SECRET_ACCESS_KEY', 'USERNAME', 'SSH_CONNECTION'):
            self.assertNotIn(name, text)

    def test_writer_refuses_a_record_holding_a_secret_value(self):
        leaked = json.dumps(dict(env=PLAN))
        with self.assertRaises(ValueError) as e:
            ce.assert_no_secret_values(leaked, SESSION)
        self.assertNotIn(FAKE_SECRET, str(e.exception))
        self.assertIn('NVIDIA_API_KEY', str(e.exception))

    def test_secret_value_under_a_harmless_name_is_still_caught(self):
        sneaky = dict(PLAN, PYTHONPATH=FAKE_SECRET)
        with self.assertRaises(ValueError):
            job_text(sneaky, SESSION)

    def test_missing_required_variable_raises(self):
        plan = {k: v for k, v in PLAN.items() if k != 'OMP_NUM_THREADS'}
        with self.assertRaises(KeyError):
            ce.stage_env(plan)

    def test_allowlist_holds_no_secret_like_name(self):
        ce.check_names(dict.fromkeys(ce.STAGE_VARS + ce.BASE_VARS, 'x'))


class ProcessEnvironment(unittest.TestCase):
    def test_collector_inherits_only_os_basics_and_stage_vars(self):
        env = ce.process_env(ce.stage_env(PLAN), SESSION)
        self.assertNotIn(FAKE_SECRET, env.values())
        self.assertEqual(set(env), {'SystemRoot', 'TEMP', 'USERNAME'} | set(ce.STAGE_VARS))
        self.assertEqual(env['PATH'], 'value-PATH')   # the stage's PATH wins over the session's

    def test_user_name_reaches_the_collector(self):
        # torch.compile resolves its cache dir via getpass.getuser(); on Windows that needs USERNAME or
        # the shared worker dies at import (a stage once failed this way before starting any game).
        env = ce.process_env(ce.stage_env(PLAN), SESSION)
        self.assertEqual(env['USERNAME'], 'someone')

    def test_secret_like_name_in_stage_vars_is_rejected(self):
        with self.assertRaises(ValueError):
            ce.process_env({'MY_API_KEY': 'x'}, SESSION)


if __name__ == '__main__':
    unittest.main()
