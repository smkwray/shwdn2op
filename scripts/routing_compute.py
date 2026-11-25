"""Bind compute permission to the routing lines that govern this project's compute, and nothing else.

The digest covers the Global section's `all:` and per-device lines plus this project's own section. Delegate,
consult and fast-mode prose, the burn schedule, other projects' sections and the owner-presence windows (read live
by the presence gate) are left out, so an edit there never holds a collector. A missing section fails loudly.
"""
import hashlib
from pathlib import Path
import re
import time

PROJECT = 'shwdn2op'
DEVICE_LINE = re.compile(r'- [A-Z][A-Z0-9]*:')


def sections(text):
    found, name = {}, None
    for line in text.splitlines():
        if line.startswith('## '):
            name = line[3:].strip();found[name] = []
        elif name is not None:
            found[name].append(line.rstrip())
    return found


def compute_lines(text):
    found = sections(text)
    for required in ('Global', PROJECT):
        if required not in found:raise ValueError(f'Routing section missing: {required}')
    global_lines = [l for l in found['Global'] if l.startswith('- all:') or DEVICE_LINE.match(l)]
    if not any(l.startswith('- all:') for l in global_lines):raise ValueError('Global all: line missing')
    project_lines = [l for l in found[PROJECT] if l.strip()]
    if not project_lines:raise ValueError(f'Routing section empty: {PROJECT}')
    return ['## Global'] + global_lines + ['## ' + PROJECT] + project_lines


def digest(path):
    return hashlib.sha256('\n'.join(compute_lines(Path(path).read_text())).encode()).hexdigest()


def check(plan):
    allowed = {plan['routingComputeSha256']}
    for transition in plan.get('routingTransitions', []):
        if time.time() >= transition['notBeforeEpoch']:
            allowed.add(transition['computeSha256'])
    assert digest(plan['routingFile']) in allowed, 'Compute routing changed; re-read the authority'
