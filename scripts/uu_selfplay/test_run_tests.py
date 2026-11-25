"""run_tests.py must run every test module here under either naming convention (test_*.py and *_test.py): a module it
never discovers is one whose failures the gate never reports."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_tests


class Discovery(unittest.TestCase):
    def test_runs_modules_of_both_naming_conventions_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            body = 'import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n'
            for name in ('test_prefixed.py', 'suffixed_test.py'):
                (d / name).write_text(body)
            (d / 'helper.py').write_text('raise SystemExit(1)\n')
            out = io.StringIO()
            with patch.object(run_tests, 'HERE', d), patch.object(run_tests, 'FORK_TESTS', d / 'absent'), contextlib.redirect_stdout(out):
                code = run_tests.main([])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn('OK       test_prefixed: 1 tests', out.getvalue())
        self.assertIn('OK       suffixed_test: 1 tests', out.getvalue())
        self.assertIn('2/2 modules OK', out.getvalue())


    def test_refuses_a_fork_that_is_not_the_pinned_tree(self):
        # Why: setup and the worker both refuse a fork that is not the pinned tree, so a gate that passed with a stale
        # pin would ship a fork nobody can install.
        with tempfile.TemporaryDirectory() as d:
            pins = Path(d) / 'source-pins.json';pins.write_text('{"metamon": {"tree_sha256": "' + '0' * 64 + '"}}')
            out = io.StringIO()
            with patch.object(run_tests, 'PINS', pins), contextlib.redirect_stdout(out):
                code = run_tests.main(['test_slot_seed'])
        self.assertEqual(code, 1)
        self.assertIn('fork pin', out.getvalue())


if __name__ == '__main__':
    unittest.main()
