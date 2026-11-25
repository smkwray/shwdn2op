"""Inputs some tests need that the checkout does not carry; without them those tests skip and say why.

DATA     Metamon's large data files (vendor/metamon/data.sha256; the dex among them) are not in the vendored fork. They are
         present when the fork on the import path was assembled with them: run_tests.py --metamon-data DIR.
FIXTURE  a recorded public simulator protocol fixture (JSON with 'rows'): run_tests.py --fixture FILE (UU_TESTS_FIXTURE).
"""
import importlib.util, os, unittest
from pathlib import Path

DATA_REASON = 'needs the Metamon data files: run scripts/uu_selfplay/run_tests.py --metamon-data DIR'
FIXTURE_REASON = 'needs a recorded simulator fixture: run scripts/uu_selfplay/run_tests.py --fixture FILE'
FIXTURE = os.environ.get('UU_TESTS_FIXTURE')


def data_present():
    spec = importlib.util.find_spec('metamon')
    roots = list(spec.submodule_search_locations or []) if spec else []
    return any((Path(r) / 'backend/showdown_dex/static/moves/gen9moves.json').is_file() for r in roots)


needs_data = unittest.skipUnless(data_present(), DATA_REASON)
needs_fixture = unittest.skipUnless(FIXTURE, FIXTURE_REASON)


def require(data=True, fixture=False):
    """For modules that use these inputs at import time: skip the whole module with the reason."""
    if data and not data_present():raise unittest.SkipTest(DATA_REASON)
    if fixture and not FIXTURE:raise unittest.SkipTest(FIXTURE_REASON)
