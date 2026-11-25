import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { renameWithRetry } from './rename_retry.js';

const failing = (codes: string[]) => {
  const calls: string[] = [];
  const rename = async (from: string, to: string) => {
    calls.push(`${from}->${to}`);
    const code = codes.shift();
    if (code) throw Object.assign(new Error(code), { code });
  };
  return { calls, rename };
};

// A reader holding throughput.json for a moment must not kill a collection worker mid-stage.
test('transient EPERM from a concurrent reader is retried until the replace lands', async () => {
  const { calls, rename } = failing(['EPERM', 'EPERM']);
  assert.equal(await renameWithRetry('a.tmp', 'a.json', { rename, delayMs: 0 }), 3);
  assert.equal(calls.length, 3);
});

// A target that stays locked is a real fault: the worker must still fail loudly, not loop or drop the update.
test('a rename that keeps failing still raises after the bounded tries', async () => {
  const { calls, rename } = failing(Array(20).fill('EPERM'));
  await assert.rejects(renameWithRetry('a.tmp', 'a.json', { rename, delayMs: 0 }), { code: 'EPERM' });
  assert.equal(calls.length, 10);
});

test('a non-transient error is not retried', async () => {
  const { calls, rename } = failing(['ENOENT']);
  await assert.rejects(renameWithRetry('a.tmp', 'a.json', { rename, delayMs: 0 }), { code: 'ENOENT' });
  assert.equal(calls.length, 1);
});

test('replaces the target on a real filesystem', async () => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'rename-retry-'));
  try {
    await fs.writeFile(path.join(dir, 'throughput.json'), 'old');
    await fs.writeFile(path.join(dir, 'throughput.tmp'), 'new');
    assert.equal(await renameWithRetry(path.join(dir, 'throughput.tmp'), path.join(dir, 'throughput.json')), 1);
    assert.equal(await fs.readFile(path.join(dir, 'throughput.json'), 'utf8'), 'new');
  } finally {
    await fs.rm(dir, { recursive: true, force: true });
  }
});
