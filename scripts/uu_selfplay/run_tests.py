"""Run every uu_selfplay test module (test_*.py and *_test.py) with the environment the tests need, one module per
process.

    python scripts/uu_selfplay/run_tests.py [--metamon-data DIR] [--fixture FILE] [MODULE ...]

Environment it sets for each module (the tests do not depend on anything else from the caller's shell):
  PYTHONPATH        the vendored Metamon fork (vendor/metamon; or an assembled copy with its data, see below),
                    scripts/uu_eval, scripts and scripts/uu_selfplay;
  METAMON_CACHE_DIR a fresh temporary directory.
--metamon-data DIR  a directory that holds Metamon's 24 large data files (an upstream checkout or an existing run
                    source). The fork is then assembled with them under tmp/test-metamon/<tree hash>/ (hash-checked
                    by vendor/metamon/assemble.py) and used instead, so tests that need the dex data run. Without it,
                    those tests skip and say why (gate_inputs.py).
--fixture FILE      a recorded public simulator protocol fixture (JSON with 'rows'), passed as UU_TESTS_FIXTURE to the
                    harness tests that replay one (test_batch_session, test_native_legal). Without it they skip and say why.
It first refuses unless vendor/metamon assembles to the tree source-pins.json pins, and it also runs the fork's own
tests (vendor/metamon/tests, reported as 'fork'). Each module runs in its own process, so global state (e.g. Metamon's GenData) never leaks between modules. Prints one
line per module and a total; exits 1 if any module fails or errors, 0 otherwise. Skips are printed with their reasons.
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent;ROOT = HERE.parents[1];FORK = ROOT / 'vendor' / 'metamon'
PINS, FORK_TESTS = HERE / 'source-pins.json', FORK / 'tests'


def tree_hash(fork):
    """The assembled tree's hash: fork files (minus the 24 data paths) plus data.sha256's entries (assemble.py's rule)."""
    data = dict(line.split('  ', 1)[::-1] for line in (fork / 'data.sha256').read_text().splitlines() if line.strip())
    rows = {}
    for p in sorted((fork / 'metamon').rglob('*')):
        rel = p.relative_to(fork).as_posix()
        if p.is_file() and '__pycache__' not in p.parts and not rel.endswith('.pyc') and rel not in data:
            rows[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    rows.update({k.strip(): v.strip() for k, v in data.items()})
    return hashlib.sha256(''.join(f'{h}  {p}\n' for p, h in sorted(rows.items())).encode()).hexdigest()


def assembled(data_dir):
    expect = tree_hash(FORK);dest = ROOT / 'tmp' / 'test-metamon' / expect[:12]
    if not (dest / 'metamon').exists():
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(FORK / 'assemble.py'), 'build', str(dest), '--data-from', str(data_dir), '--expect', expect], check=True)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metamon-data', type=Path);ap.add_argument('--fixture', type=Path);ap.add_argument('modules', nargs='*')
    a = ap.parse_args(argv)
    pin = json.loads(PINS.read_text())['metamon']['tree_sha256']
    if tree_hash(FORK) != pin:  # setup and the worker both refuse a fork that is not the pinned tree
        print(f'FAIL     fork pin: vendor/metamon assembles to {tree_hash(FORK)}, source-pins.json pins {pin}')
        return 1
    metamon = assembled(a.metamon_data) if a.metamon_data else FORK
    modules = a.modules or sorted({p.stem for pattern in ('test_*.py', '*_test.py') for p in HERE.glob(pattern)}) + (['fork'] if FORK_TESTS.is_dir() else [])
    failed = [];skipped = []
    for name in modules:
        with tempfile.TemporaryDirectory(prefix='metamon-cache-') as cache:
            env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'METAMON_CACHE_DIR', 'UU_TESTS_FIXTURE')}
            env.update(PYTHONPATH=os.pathsep.join(map(str, [metamon, ROOT / 'scripts' / 'uu_eval', ROOT / 'scripts', HERE])), METAMON_CACHE_DIR=cache)
            if a.fixture:env['UU_TESTS_FIXTURE'] = str(a.fixture.resolve(strict=True))
            command = ['discover', '-v', '-s', str(FORK_TESTS)] if name == 'fork' else ['-v', name]  # 'fork': vendor/metamon/tests
            r = subprocess.run([sys.executable, '-m', 'unittest', *command], cwd=HERE, env=env, capture_output=True, text=True)
        out = r.stderr + r.stdout
        ran = re.search(r'^Ran (\d+) tests?', out, re.M);skips = re.findall(r"^((?:test|setUpModule|setUpClass)\S*) .*\.\.\. skipped '(.*)'$", out, re.M)
        count = int(ran.group(1)) if ran else 0   # a module whose setUpModule skips runs 0 tests and says why
        verdict = 'FAIL' if r.returncode else 'OK' if count else 'SKIPPED' if skips else 'NO TESTS'
        if verdict in ('FAIL', 'NO TESTS'):failed.append(name)
        if verdict == 'SKIPPED':skipped.append(name)
        print(f'{verdict:8} {name}: {ran.group(1) if ran else 0} tests' + (f', {len(skips)} skipped' if skips else ''), flush=True)
        for test, why in skips:print(f'           skip {test}: {why}')
        if verdict == 'FAIL':print('\n'.join('           ' + l for l in out.strip().splitlines()[-12:]))
    print(f'{len(modules) - len(failed) - len(skipped)}/{len(modules)} modules OK' + (f'; skipped whole: {", ".join(skipped)}' if skipped else '')
          + (f'; failing: {", ".join(failed)}' if failed else ''))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
