"""preview_gate.py through the real simulator, decoder and lead model (needs the repo's pokemon-showdown, node and the
assembled metamon fork; run with the metamon-port venv). A team the lead model refuses fails every game of its pair:
the gate must name exactly such a team, and pass a supply without one. Its receipt is evidence for one runtime, source
and simulator only, so it must refuse to preview under a runtime that drifted from its manifest, or a source tree or
simulator other than the expected one."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
PS = ROOT / 'node_modules/pokemon-showdown'
SOURCE = Path(os.environ.get('SHWDN2OP_MLX_SOURCE', ROOT / 'tmp/metamon-port/fork'))
NODE = shutil.which('node')
TEAMS = {'plain': ROOT / 'examples/gen9uu-scizor-proposal.txt', 'cosmetic': ROOT / 'examples/gen9uu-cosmetic-forme.txt'}
LEAD = 'scripts/metamon_port/lead_model.py'
# The pre-fix comparison: request details against the decoder's species, both only lower-cased.
OLD = '        return pokemon_name(dex[key]["name"]) if key in dex else key\n'


def runtime(base, lead_text):
    """A frozen runtime as attempt.py's build_runtime lays it out: base/runtime/... plus base/runtime-manifest.json."""
    (base / 'runtime' / LEAD).parent.mkdir(parents=True)
    (base / 'runtime' / LEAD).write_text(lead_text)
    (base / 'runtime-manifest.json').write_text(json.dumps({LEAD: hashlib.sha256(lead_text.encode()).hexdigest()}))
    return base / 'runtime'


def mirror(src, dst, tops):
    """dst links every file of src's tops (a file's bytes are read through the link), so one file can then be changed."""
    for top in tops:
        for p in (src / top).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                (dst / p.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                (dst / p.relative_to(src)).symlink_to(p)
    return dst


def change(path):
    text = path.read_text()
    path.unlink()
    path.write_text(text + ('\n// changed\n' if path.suffix in ('.js', '.ts') else '\n# changed\n'))


@unittest.skipUnless(NODE and (PS / 'dist/sim/index.js').exists() and (SOURCE / 'metamon').is_dir()
                     and importlib.util.find_spec('poke_env') is not None,
                     f'needs node, {PS}, the assembled fork at {SOURCE} and the metamon venv (poke_env)')
class PreviewGate(unittest.TestCase):
    def gate(self, runtime, out, *extra, source=SOURCE, showdown=PS):
        packed = json.loads(subprocess.run([NODE, '-e', 'const {Teams}=require(process.argv[1]);const fs=require("fs");'
                                            'console.log(JSON.stringify(process.argv.slice(2).map(f=>Teams.pack(Teams.import(fs.readFileSync(f,"utf8"))))))',
                                            str(PS), *map(str, TEAMS.values())], capture_output=True, text=True, check=True).stdout)
        seats = [dict(familySha256=f, packed=p) for f, p in zip(TEAMS, packed)]
        manifest = out / 'manifest-final.json'
        manifest.write_text(json.dumps(dict(pairs=[dict(seats=seats)])))
        receipt = out / 'receipt.json'
        rc = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/uu_eval/preview_gate.py'), '--manifest', str(manifest),
                             '--runtime', str(runtime), '--source', str(source), '--showdown', str(showdown), '--node', NODE,
                             '--out', str(receipt), *extra], capture_output=True, text=True).returncode
        return rc, json.loads(receipt.read_bytes())

    def test_passes_every_team_the_lead_model_accepts_and_names_each_one_it_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            text = (ROOT / LEAD).read_text()
            rc, receipt = self.gate(runtime(d / 'new', text), d)
            self.assertEqual((rc, receipt['ok'], receipt['teams'], receipt['bad'], receipt['runtimeVerified']), (0, True, 2, {}, True))
            self.assertEqual(receipt['runtimeManifestSha256'], hashlib.sha256((d / 'new/runtime-manifest.json').read_bytes()).hexdigest())
            self.assertEqual(text.count(OLD), 1)
            rc, receipt = self.gate(runtime(d / 'old', text.replace(OLD, '        return key\n')), d)
            self.assertEqual((rc, receipt['ok'], receipt['bad']), (1, False, {'cosmetic': 'team_unmatched'}))

    def block_gate(self, d, texts):
        """The gate over a progress-screen block holding these Showdown export texts (family -> text)."""
        (d / 'out').mkdir()
        families = []
        for family, text in texts.items():
            rel = f'teams/{family}.txt'
            (d / 'out/pool' / rel).parent.mkdir(parents=True, exist_ok=True);(d / 'out/pool' / rel).write_text(text)
            families.append(dict(family=family, key=family, source=rel, sha256=hashlib.sha256(text.encode()).hexdigest()))
        block = d / 'out/block.json'
        block.write_text(json.dumps(dict(schema='uu-certification-block@1', certification=False, families=families)))
        receipt = d / 'receipt.json'
        rc = subprocess.run([sys.executable, '-I', str(ROOT / 'scripts/uu_eval/preview_gate.py'), '--manifest', str(block),
                             '--runtime', str(runtime(d / 'new', (ROOT / LEAD).read_text())), '--source', str(SOURCE),
                             '--showdown', str(PS), '--node', NODE, '--out', str(receipt)], capture_output=True, text=True).returncode
        return rc, json.loads(receipt.read_bytes())

    def test_gates_a_screen_block_whose_teams_are_showdown_exports(self):
        # Why: a progress-screen block keeps each team as its pool file (Showdown export text), not packed; the gate
        # must preview those teams exactly as it previews a supply manifest's packed ones.
        with tempfile.TemporaryDirectory() as d:
            rc, r = self.block_gate(Path(d), {family: path.read_text() for family, path in TEAMS.items()})
            self.assertEqual((rc, r['ok'], r['teams'], r['bad']), (0, True, len(TEAMS), {}))
            self.assertIn('native_team.mjs', r['producer'])

    def test_a_team_the_validator_refuses_is_named_and_never_previewed(self):
        # Why: execution validates every team before its game and refuses an illegal one, so the gate prepares each team
        # the same way (native_team.mjs) and fails an illegal team by name rather than certifying a team no game plays.
        legal = TEAMS['plain'].read_text()
        illegal = legal.replace('- Rapid Spin\n', '- Spore\n')
        self.assertNotEqual(illegal, legal)
        with tempfile.TemporaryDirectory() as d:
            rc, r = self.block_gate(Path(d), {'plain': legal, 'illegal': illegal})
            self.assertEqual((rc, r['ok'], r['teams'], sorted(r['bad'])), (1, False, 2, ['illegal']))
            self.assertTrue(r['bad']['illegal'].startswith('invalid_team: '), r['bad'])

    def test_refuses_a_runtime_that_differs_from_its_manifest_or_has_none(self):
        # A receipt names the runtime by its manifest, so a copy whose lead model changed under an unchanged manifest
        # would certify the old lead model while the new one runs: it must be refused before any preview.
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r0 = runtime(d / 'r0', (ROOT / LEAD).read_text())
            shutil.copytree(d / 'r0', d / 'r1')
            (d / 'r1/runtime' / LEAD).write_text((ROOT / LEAD).read_text().replace(OLD, '        return key\n'))
            rc, receipt = self.gate(d / 'r1/runtime', d)
            self.assertEqual((rc, receipt['ok']), (2, False))
            self.assertIn(LEAD, receipt['refused'])
            self.assertNotIn('runtimeVerified', receipt)
            (d / 'r1/runtime-manifest.json').unlink()
            rc, receipt = self.gate(d / 'r1/runtime', d)
            self.assertEqual((rc, receipt['ok']), (2, False))
            self.assertIn('no runtime manifest', receipt['refused'])
            (d / 'r0/runtime-manifest.json').write_text(json.dumps({}))
            rc, receipt = self.gate(r0, d)
            self.assertEqual((rc, receipt['ok']), (2, False))
            self.assertIn(f'does not list {LEAD}', receipt['refused'])

    def test_binds_the_source_tree_and_simulator_it_ran(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            r = runtime(d / 'r', (ROOT / LEAD).read_text())
            rc, receipt = self.gate(r, d)
            self.assertEqual(rc, 0)
            tree, simulator = receipt['sourceTreeSha256'], receipt['simulatorDigest']
            expect = ('--expect-source-tree', tree, '--expect-simulator-digest', simulator)
            self.assertEqual(self.gate(r, d, *expect)[0], 0)
            source = mirror(SOURCE, d / 'source', ['metamon'])
            change(source / 'metamon/__init__.py')
            rc, receipt = self.gate(r, d, *expect, source=source)
            self.assertEqual((rc, receipt['ok']), (2, False))
            self.assertIn(f'not the expected {tree}', receipt['refused'])
            showdown = mirror(PS, d / 'ps', ['dist', 'data', 'config'])
            change(showdown / 'data/formats-data.ts')
            rc, receipt = self.gate(r, d, *expect, showdown=showdown)
            self.assertEqual((rc, receipt['ok']), (2, False))
            self.assertIn(f'not the expected {simulator}', receipt['refused'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
