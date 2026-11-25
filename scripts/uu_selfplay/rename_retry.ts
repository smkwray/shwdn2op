/** Atomic replace that survives a concurrent reader on Windows.
 *
 * batch_collect.py polls each worker's throughput.json while the Node worker renames throughput.tmp over it. Python's
 * open() on Windows does not grant FILE_SHARE_DELETE, so a rename landing mid-read fails with EPERM (seen on a native
 * collection stage, which killed the worker after 23 completed games). The reader already tolerates errors; the writer
 * retries briefly and rethrows if the target stays locked.
 */
import fs from 'node:fs/promises';

const TRANSIENT = new Set(['EPERM', 'EACCES', 'EBUSY']);

export async function renameWithRetry(
  from: string,
  to: string,
  { tries = 10, delayMs = 20, rename = fs.rename }: { tries?: number; delayMs?: number; rename?: (a: string, b: string) => Promise<void> } = {},
): Promise<number> {
  for (let attempt = 1; ; attempt++) {
    try {
      await rename(from, to);
      return attempt;
    } catch (error: any) {
      if (!TRANSIENT.has(error?.code) || attempt >= tries) throw error;
      await new Promise((resolve) => setTimeout(resolve, delayMs * attempt));
    }
  }
}
