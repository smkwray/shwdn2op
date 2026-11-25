"""strata_split.py: staged POVs become one hard-linked block tree per sampler stratum that freeze_pile.py accepts.

Why: the sampler needs exactly one directory per opponent group x learner seat with both POVs of every battle in it,
and freeze_pile.py can only split by model directory. A wrong, partial or copied split would silently change the
training mixture, so every refusal below is a gate, and the output must be links to the verified bytes. Synthetic
piles only.
"""
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import strata_split as ss

HERE = Path(__file__).resolve().parent
GROUPS = ['e34', 'self']
STRATA = [f'{g}-{s}' for g in GROUPS for s in ('p1', 'p2')]
# (host, stage, block, rows carry hashes): blocks mix strata; the tail stage is hashed only at freeze time.
STAGES = [('hosta', 'run-a/production-0000', 'production-0000', True),
          ('hostb', 'run-b/production-0003', 'production-0003', True),
          ('hostb', 'tail/production-0000/games', 'games', False)]
FORK_DECODER = {'source_sha256':{'source/metamon/env/metamon_battle.py':'0'*64}}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Pile:
    """Twelve battles: stratum n % 4, stage n % 3, so each stratum holds six POVs over three blocks on two hosts."""
    def __init__(self, root):
        self.root, self.src = root, root/'src'
        self.battles = [dict(tag=f'g3d4-train-{n:06d}', stratum=STRATA[n % 4], at={'p1':STAGES[n % 3], 'p2':STAGES[n % 3]})
                        for n in range(12)]
        self.meta_override = {}

    def rel(self, tag, side, stage):
        g, seat = self.stratum(tag)
        model = 'learner' if side == seat or g == 'self' else 'G0'
        name = f'metamon-gen9uu-{tag}_Unrated_{side}_vs_other_01-01-2026_{"WIN" if side == seat else "LOSS"}.json.lz4'
        return f'{stage[1]}/server/piles/{stage[2]}/{model}/metamon/gen9uu/{name}', model

    def stratum(self, tag):
        return tuple(next(b for b in self.battles if b['tag'] == tag)['stratum'].split('-'))

    def build(self):
        self.rows, sums = [], {}
        for b in self.battles:
            g, seat = b['stratum'].split('-')
            for side in ('p1', 'p2'):
                stage = b['at'][side];host, _, block, hashed = stage;rel, model = self.rel(b['tag'], side, stage)
                payload = f'trajectory {b["tag"]} {side}'.encode()
                meta = dict(battle_tag=b['tag'], player=side, opponent='opponent', team_file='teams/SET/gen9uu/team',
                            result='WIN' if side == seat else 'LOSS', finished=True, won=side == seat, hit_time_limit=False,
                            invalid_actions=0, parse_errors=0, purpose='selfplay', training_eligible=True)
                meta.update(self.meta_override.get((b['tag'], side), {}));meta = json.dumps(meta).encode()
                manifest_rel = f'{stage[1]}/server/{block}-manifest.json';manifest = json.dumps(FORK_DECODER).encode()
                for r, data in ((rel, payload), (rel+'.meta', meta), (manifest_rel, manifest)):
                    path = self.src/host/r;path.parent.mkdir(parents=True, exist_ok=True);path.write_bytes(data)
                    if not hashed:sums.setdefault(host, {})[r] = sha(data)
                entry = lambda r, data: dict(path=f'/staging/{host}/{r}', size=len(data), sha256=sha(data) if hashed else None,
                                             shaSource='synthetic')
                self.rows.append(dict(id=b['tag'], side=side, opponentGroup=g, learnerSeat=seat, host=host,
                                      status='hashed' if hashed else 'hash-at-freeze', **entry(rel, payload), relPath=rel,
                                      meta=entry(rel+'.meta', meta), stageManifest=entry(manifest_rel, manifest), block=block, model=model))
        self.sums = []
        for host, rows in sums.items():
            path = self.root/f'{host}-hash-at-freeze.sha256';path.write_text(''.join(f'{h}  {r}\n' for r, h in sorted(rows.items())))
            self.sums.append(f'{host}={path}')
        self.slots = [dict(id=b['tag'], split='train', opponentGroup=b['stratum'].split('-')[0], learnerSeat=b['stratum'].split('-')[1],
                           families={}, models={}, policySeed=n) for n, b in enumerate(self.battles)]
        self.write()
        return self

    def write(self):
        (self.root/'sources.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        (self.root/'slots.json').write_text(json.dumps(self.slots))

    def counts(self):
        return {s:2*sum(b['stratum'] == s for b in self.battles) for s in STRATA}

    def split(self, out, **kw):
        kw = {'expect':self.counts(), 'hash_at_freeze':self.sums, **kw}
        return ss.split(out, self.root/'sources.jsonl', self.src, self.root/'slots.json', GROUPS, **kw)

    def tree(self):
        return {p.relative_to(self.src).as_posix():sha(p.read_bytes()) for p in sorted(self.src.rglob('*')) if p.is_file()}


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory();self.root = Path(self.tmp.name);self.pile = Pile(self.root).build()

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, out, *extra):
        args = [sys.executable, str(HERE/'strata_split.py'), str(out), '--sources', str(self.root/'sources.jsonl'),
                '--src-root', str(self.pile.src), '--slots', str(self.root/'slots.json'), '--groups', ','.join(GROUPS),
                *[f'--expect={s}={c}' for s, c in self.pile.counts().items()], *[f'--hash-at-freeze={x}' for x in self.pile.sums], *extra]
        return subprocess.run(args, capture_output=True, text=True)

    def refuses(self, pattern, **kw):
        with self.assertRaisesRegex(ValueError, pattern):self.pile.split(self.root/'out', **kw)
        self.assertFalse((self.root/'out').exists() and any((self.root/'out').rglob('*')), 'a refused split wrote output')

    def test_split_links_verified_bytes_deterministically_and_freeze_pile_accepts_a_stratum(self):
        before = self.pile.tree()
        dry = self.cli(self.root/'dry', '--dry-run')
        self.assertEqual(dry.returncode, 0, dry.stderr);self.assertFalse((self.root/'dry').exists())
        runs = [self.cli(self.root/f'out{i}') for i in (1, 2)]
        for run in runs:self.assertEqual(run.returncode, 0, run.stderr)
        first, second = ((self.root/f'out{i}/split.json').read_bytes() for i in (1, 2))
        self.assertEqual(first, second)  # same inputs, same result and digests, wherever OUT is
        result = json.loads(first)
        self.assertEqual({**json.loads(dry.stdout), 'dryRun':False}, result)
        self.assertEqual({s:v['povs'] for s, v in result['strata'].items()}, self.pile.counts())
        self.assertEqual((result['povs'], result['battles']), (24, 12))
        self.assertEqual(self.pile.tree(), before)  # the source tree is never written
        out = self.root/'out1';linked = [p for p in out.rglob('*') if p.is_file() and p.parent != out]
        self.assertEqual(len(linked), result['links'])
        for p in linked:  # every output is the staged inode, now linked from both runs
            src = self.pile.src/Path(*p.relative_to(out).parts[1:])
            self.assertEqual((os.stat(p).st_ino, os.stat(p).st_dev), (os.stat(src).st_ino, os.stat(src).st_dev))
            self.assertGreaterEqual(os.stat(p).st_nlink, 3)
        # Both POVs of a p1-learner battle, the opponent's p2 POV included, sit in the p1 stratum.
        opponent = next(r for r in self.pile.rows if r['learnerSeat'] == 'p1' and r['side'] == 'p2')
        self.assertTrue((out/f'{opponent["opponentGroup"]}-p1'/opponent['host']/opponent['relPath']).is_file())
        self.assertFalse(any((out/f'{opponent["opponentGroup"]}-p2').rglob(Path(opponent['relPath']).name)))
        # freeze_pile.py, unmodified, accepts one stratum's block list: every POV kept, paired and unexcluded.
        blocks = (out/'e34-p1.blocks').read_text().split()
        self.assertEqual(len(blocks), 3)
        run = subprocess.run([sys.executable, str(HERE/'freeze_pile.py'), str(self.root/'pile-0'), *blocks], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        frozen = json.loads((self.root/'pile-0/manifest.json').read_text())
        self.assertEqual((frozen['trajectories'], frozen['battles'], frozen['excluded']), (6, 3, {}))
        self.assertEqual({k['battle_tag'] for k in frozen['kept']}, {b['tag'] for b in self.pile.battles if b['stratum'] == 'e34-p1'})

    def test_staged_bytes_must_match_the_recorded_hashes(self):
        row = self.pile.rows[0];path = self.pile.src/row['host']/row['relPath']
        path.write_bytes(path.read_bytes().replace(b'trajectory', b'TRAJECTORY'))
        self.refuses('trajectory .* sha256 mismatch')

    def test_sidecar_and_hash_at_freeze_bytes_are_checked_too(self):
        row = next(r for r in self.pile.rows if r['sha256'] is None);path = self.pile.src/row['host']/(row['relPath']+'.meta')
        path.write_bytes(path.read_bytes().replace(b'opponent', b'OPPONENT'))
        self.refuses('sidecar .* sha256 mismatch')

    def test_a_row_without_any_recorded_hash_is_refused(self):
        self.refuses('has no recorded sha256', hash_at_freeze=[])

    def test_hash_at_freeze_must_agree_with_a_recorded_hash(self):
        row = self.pile.rows[0];sums = self.root/'hosta.sha256';sums.write_text(f'{"f"*64}  {row["relPath"]}\n')
        self.refuses('sources and hash-at-freeze disagree', hash_at_freeze=[*self.pile.sums, f'hosta={sums}'])

    def test_rows_sharing_a_stage_manifest_must_record_its_one_hash(self):
        self.pile.rows[-2]['stageManifest']['sha256'] = 'f'*64;self.pile.write()
        self.refuses('stage manifest .* sha256 mismatch')

    def test_a_row_must_reference_its_own_stage_manifest(self):
        self.pile.rows[4]['stageManifest']['path'] = '/staging/hosta/other/server/production-0000-manifest.json';self.pile.write()
        self.refuses('stageManifest is not')

    def test_missing_rows_and_paths_outside_the_layout_are_refused(self):
        self.pile.rows[0]['status'] = 'MISSING';self.pile.write()
        self.refuses('MISSING in sources')
        self.pile.build();self.pile.rows[0]['relPath'] = '../'+self.pile.rows[0]['relPath'];self.pile.write()
        self.refuses('Unsafe relPath')
        self.pile.build();self.pile.rows[0]['model'] = 'G0' if self.pile.rows[0]['model'] == 'learner' else 'learner';self.pile.write()
        self.refuses('relPath is not <stage>')

    def test_a_listed_trajectory_missing_from_the_stage_is_refused(self):
        row = self.pile.rows[3];(self.pile.src/row['host']/row['relPath']).unlink()
        self.refuses('Missing trajectory')

    def test_a_trajectory_without_its_sidecar_is_refused(self):
        row = self.pile.rows[3];(self.pile.src/row['host']/(row['relPath']+'.meta')).unlink()
        self.refuses('Missing sidecar')

    def test_an_orphan_trajectory_in_the_stage_is_refused(self):
        row = self.pile.rows[0];stray = (self.pile.src/row['host']/row['relPath']).with_name('metamon-gen9uu-stray.json.lz4')
        stray.write_bytes(b'stray')
        self.refuses('orphan staged file')

    def test_an_orphan_sidecar_in_the_stage_is_refused(self):
        row = self.pile.rows[0];stray = (self.pile.src/row['host']/row['relPath']).with_name('metamon-gen9uu-stray.json.lz4.meta')
        stray.write_bytes(b'{}')
        self.refuses('orphan staged file')

    def test_a_duplicate_pov_row_is_refused(self):
        self.pile.rows.append(dict(self.pile.rows[0]));self.pile.write()
        self.refuses('Duplicate POV')

    def test_one_file_claimed_by_two_battles_is_refused(self):
        a, b = self.pile.rows[0], self.pile.rows[12]  # same stage, side and model; different battles
        self.assertEqual((a['host'], a['block'], a['side'], a['model']), (b['host'], b['block'], b['side'], b['model']))
        b.update(relPath=a['relPath'], path=a['path']);self.pile.write()
        self.refuses('Duplicate file')

    def test_an_undeclared_battle_or_group_is_refused(self):
        del self.pile.slots[5];self.pile.write()
        self.refuses('no declared slot')
        self.pile.build();self.pile.slots[5]['opponentGroup'] = 'recent';self.pile.write()
        self.refuses('outside the declared split, group or seat')

    def test_a_row_disagreeing_with_its_slot_is_refused(self):
        for row in self.pile.rows:  # rows still name the old stratum; the slot moves the battle
            if row['id'] == self.pile.slots[0]['id']:row['learnerSeat'] = 'p2'
        self.pile.write()
        self.refuses('disagrees with its slot')

    def test_an_odd_stratum_is_refused(self):
        row = self.pile.rows.pop(1);self.pile.write()
        for r in (row['relPath'], row['relPath']+'.meta'):(self.pile.src/row['host']/r).unlink()
        self.refuses('Odd POV count')

    def test_an_even_stratum_of_unpaired_povs_is_refused(self):
        tags = [b['tag'] for b in self.pile.battles if b['stratum'] == 'e34-p1'][:2]
        for row in [r for r in self.pile.rows if r['id'] in tags and r['side'] == 'p2']:
            self.pile.rows.remove(row)
            for r in (row['relPath'], row['relPath']+'.meta'):(self.pile.src/row['host']/r).unlink()
        self.pile.write()
        self.refuses('lacks both seats')

    def test_a_battle_split_across_block_directories_is_refused(self):
        shutil.rmtree(self.pile.src);self.pile.battles[0]['at']['p2'] = STAGES[1];self.pile.build()
        self.refuses('lacks both seats in one stratum block directory')

    def test_counts_must_equal_the_expected_strata(self):
        self.refuses('Stratum POV counts', expect={**self.pile.counts(), 'e34-p1':8})
        self.refuses('--expect must name exactly the strata', expect={s:c for s, c in self.pile.counts().items() if s != 'self-p2'})

    def test_a_non_empty_or_overlapping_output_is_refused(self):
        (self.root/'out').mkdir();(self.root/'out/old').write_text('x')
        with self.assertRaisesRegex(ValueError, 'non-empty output'):self.pile.split(self.root/'out')
        with self.assertRaisesRegex(ValueError, 'overlaps the source tree'):self.pile.split(self.pile.src/'hosta/strata')
        self.assertFalse((self.pile.src/'hosta/strata').exists())

    def test_links_across_filesystems_fail_with_a_clear_error(self):
        def exdev(src, dst):raise OSError(errno.EXDEV, os.strerror(errno.EXDEV))
        with mock.patch.object(ss.os, 'link', exdev):
            with self.assertRaisesRegex(ValueError, 'different filesystems'):self.pile.split(self.root/'out')

    def test_outputs_must_be_the_source_inodes(self):
        with mock.patch.object(ss.os, 'link', shutil.copy2):
            with self.assertRaisesRegex(ValueError, 'is not a hard link'):self.pile.split(self.root/'out')

    def test_the_linked_tree_is_recounted(self):
        real = os.link
        def lossy(src, dst):
            if not str(dst).endswith(self.pile.rows[0]['relPath']+'.meta'):real(src, dst)
        with mock.patch.object(ss.os, 'link', lossy):
            with self.assertRaisesRegex(ValueError, 'linked tree holds'):self.pile.split(self.root/'out')

    def test_a_sidecar_naming_another_pov_is_refused(self):
        tag = self.pile.battles[2]['tag'];self.pile.meta_override[(tag, 'p1')] = {'player':'p2'}
        shutil.rmtree(self.pile.src);self.pile.build()
        self.refuses('sidecar names another POV')


if __name__ == '__main__':
    unittest.main()
