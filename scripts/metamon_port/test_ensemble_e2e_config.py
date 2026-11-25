"""Test the browser gate's config fence without opening a browser or endpoint."""
import ast
from pathlib import Path
import tempfile
import unittest


class TestConfigFence(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / 'config/local').mkdir(parents=True)
        self.live = self.root / 'config/local/metamon-live.json'
        self.live.write_text('{}')
        self.other = self.root / 'config/metamon-live-example.json'
        self.other.write_text('{}')
        self.test = self.root / 'test.json'
        self.test.write_text('{}')
        source = Path(__file__).resolve().parents[1] / 'extension_e2e.py'
        tree = ast.parse(source.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'test_worker_config')
        ns = {'ROOT': self.root}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), ns)
        self.select = ns['test_worker_config']

    def test_default_unchanged(self):
        self.assertEqual(self.select(None, None, None), self.live)

    def test_isolated_config(self):
        self.assertEqual(self.select(self.test, None, None), self.test.resolve())

    def test_live_paths_and_aliases_rejected(self):
        alias = self.root / 'alias.json'
        alias.symlink_to(self.live)
        hardlink = self.root / 'hardlink.json'
        hardlink.hardlink_to(self.live)
        for path in (self.live, self.other, alias, hardlink):
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, 'live config'):
                self.select(path, None, None)

    def test_attach_options_rejected_before_path_read(self):
        for a, f in [('http://example.invalid', None), (None, 'example'), ('example', 'example')]:
            with self.subTest(a=a, f=f), self.assertRaisesRegex(ValueError, 'forbids'):
                self.select(self.root / 'missing', a, f)

    def test_missing_refused(self):
        with self.assertRaises(FileNotFoundError):
            self.select(self.root / 'missing', None, None)


if __name__ == '__main__':
    unittest.main()
