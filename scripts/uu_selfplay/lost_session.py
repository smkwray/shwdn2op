"""Lost-session handling for a collection stage whose guard runs on a remote Windows host over ssh.

When the ssh session that runs a stage's guard drops (exit code 255), the stage may still be running remotely. The
controller waits until that guard process is gone before it reads any receipt (a live receipt is never read), records
the stage normally if the guard then reads COMPLETED with 0 owned processes and no surviving containers, and stops with
nothing recorded if it is still RUNNING or unclean.

The probe matches the guard file the controller is configured with and this stage's job file. It has no default guard
name: a probe for one guard file name while another is running sees no live guard and reads a receipt mid-run.

    lost, guard, clean = native_outcome(label, code, guard_file=cfg['nativeGuardFile'], ssh=ssh, read=read)
"""
import subprocess
import time

UNSAFE = set("'\"[]*?`")  # PowerShell -like wildcards, quotes and its escape character


def guard_probe(guard_file, label):
    """PowerShell command printing 'alive' while a python process runs `guard_file` with `<label>-job.json`, else 'gone'."""
    for name, value in (('guard file', guard_file), ('stage label', label)):
        if not value or UNSAFE & set(value):
            raise ValueError(f'{name} {value!r} is empty or holds a wildcard or quote character')
    pattern = f'*{guard_file}*[/\\]{label}-job.json*'
    return ("if (Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and $_.CommandLine -like '"
            + pattern + "' }) { 'alive' } else { 'gone' }")


def wait_exit(label, *, guard_file, ssh, on_wait=lambda label: None, limit=3 * 3600 + 900, poll=60, sleep=time.sleep,
              clock=time.time):
    """After a lost session: return True once the stage's guard process is gone; never read a receipt before that.
    An unreachable host counts as not gone. Raises TimeoutError after `limit` seconds."""
    deadline = clock() + limit
    while clock() < deadline:
        try:
            seen = ssh(guard_probe(guard_file, label), timeout=60).strip().splitlines()[-1]
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError):
            seen = 'unreachable'
        if seen == 'gone':
            return True
        on_wait(label)
        sleep(poll)
    raise TimeoutError(f'{label} guard still alive or unreachable after a lost session; no receipt read, no retry')


def native_outcome(label, code, *, guard_file, ssh, read, **wait):
    """(lost, guard receipt, clean) for a stage that exited with `code`. 255 = the session was lost, not the stage: wait
    for the guard to exit, then read its receipt. Clean = (code 0 or a lost session) and the guard COMPLETED with 0 owned
    processes and no surviving containers."""
    lost = code == 255 and wait_exit(label, guard_file=guard_file, ssh=ssh, **wait)
    guard = read(label + '-guard.json')
    clean = ((code == 0 or lost) and guard['phase'] == 'COMPLETED' and not guard['ownedProcessesAfter']
             and not guard['survivingContainers'])
    return lost, guard, clean
