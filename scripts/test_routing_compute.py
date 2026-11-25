"""Collectors hold on a routing change only when a compute rule for this project changes.

Edits to delegate, consult or burn lines do not affect where compute runs, and holding every collector on them would
cost hours of collection. A real compute edit must still hold them, and a malformed file must fail loudly.
"""
import tempfile
import unittest
from pathlib import Path

import routing_compute

BASE = """# Routing

Preamble about burns.
- Burns scheduled: provider-b from Nov 5 08:09.

## Global

- all: pace limits: provider-a 3% above pace; provider-b 3% above pace; pause project work if both limited.
- delegates: model-a high while under limit.
- consult: remote consult, 7 per day.
- never use fast mode for delegates unless explicitly authorized
- MACBOX: during owner presence, heavy work only if no other device can run it

## Owner presence

- MACBOX, WINBOX: Sat 00:00-20:00

## shwdn2op

- MACBOX: live advisor first
- WINBOX: self-play at most one battle (2 workers)

## other-project

- MACBOX: keep load light
"""


def digest_of(text):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'ROUTING.md';path.write_text(text)
        return routing_compute.digest(path)


class RoutingComputeTests(unittest.TestCase):
    def setUp(self):
        self.base = digest_of(BASE)

    def test_non_compute_edits_keep_the_digest(self):
        for old, new in [('model-a high', 'model-b xhigh'), ('7 per day', '3 per day'),
                         ('provider-b from Nov 5 08:09.', ''), ('Preamble about burns.', 'Other preamble.'),
                         ('never use fast mode', 'never ever use fast mode'),
                         ('Sat 00:00-20:00', 'Sun 00:00-17:00'), ('- MACBOX: keep load light\n', ''),
                         ('## shwdn2op\n\n', '## shwdn2op\n\n\n')]:
            with self.subTest(edit=old):
                self.assertEqual(digest_of(BASE.replace(old, new, 1)), self.base)

    def test_compute_edits_change_the_digest(self):
        for old, new in [('provider-a 3% above pace', 'provider-a 5% above pace'),
                         ('heavy work only if no other device', 'no heavy work at all'),
                         ('at most one battle', 'at most two battles'),
                         ('- MACBOX: live advisor first\n', '- MACBOX: live advisor first\n- SRVBOX: TTS first\n')]:
            with self.subTest(edit=old):
                self.assertNotEqual(digest_of(BASE.replace(old, new, 1)), self.base)

    def test_a_new_global_device_line_changes_the_digest(self):
        added = BASE.replace('- MACBOX: during owner presence', '- WINBOX: stop below 5 GB\n- MACBOX: during owner presence')
        self.assertNotEqual(digest_of(added), self.base)

    def test_missing_sections_fail_loudly(self):
        for text, message in [(BASE.replace('## Global', '## Globals'), 'Global'),
                              (BASE.replace('## shwdn2op', '## other'), 'shwdn2op'),
                              (BASE.replace('- all: pace', '- every: pace'), 'all:')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                digest_of(text)


if __name__ == '__main__':
    unittest.main()
