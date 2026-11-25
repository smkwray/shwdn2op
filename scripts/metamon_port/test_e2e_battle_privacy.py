"""Harness battles must be invite-only: test battles run under synthetic test accounts and must never be watchable by
an outside spectator, and a battle that Showdown did not make invite-only must stop the run before any play."""
import ast
import json
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'extension_e2e.py'
WANTED = {'INVITE_ONLY', 'IS_INVITE_ONLY', 'join_verdict', 'challenge'}


def load(**stubs):
    tree = ast.parse(SOURCE.read_text())
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in WANTED)
            or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in WANTED for t in n.targets))]
    ns = {'json': json, **stubs}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), 'exec'), ns)
    return ns


class FakePage:
    """A Showdown page: records what it sent; answers the invite-only check as the server configured the room."""
    def __init__(self, sent, who, invite_only=True):
        self.sent, self.who, self.invite_only, self.rooms = sent, who, invite_only, []

    def evaluate(self, js, arg=None):
        if js.startswith('r => r.endsWith'):
            return self.invite_only
        self.sent.append((self.who, js, arg))
        if '/accept' in js:
            self.rooms.append('battle-gen9uu-1-abc123pw')

    def wait_for_timeout(self, ms):
        pass


class TestBattlePrivacy(unittest.TestCase):
    def run_challenge(self, invite_only):
        sent = []
        a, b = FakePage(sent, 'a', invite_only), FakePage(sent, 'b')
        evidence = []
        ns = load(rooms_of=lambda pg: list(pg.rooms), act=lambda pg, js, arg=None: pg.evaluate(js, arg),
                  say=lambda *x: None, evidence=lambda pg, tag: evidence.append(tag),
                  live=lambda: {'rooms': [{'roomId': 'battle-gen9uu-1-abc123pw'}]},
                  Battle=lambda label, a, b, room: room)
        return ns, sent, evidence, lambda: ns['challenge'](a, b, 'testa', 'testb', 'TEAM', 'b1')

    def test_challenger_asks_for_invite_only_before_challenging(self):
        ns, sent, _, run = self.run_challenge(True)
        self.assertEqual(run(), 'battle-gen9uu-1-abc123pw')
        invite = next(i for i, (who, js, _) in enumerate(sent) if ns['INVITE_ONLY'] in js)
        challenge = next(i for i, (who, js, _) in enumerate(sent) if '/challenge' in js)
        self.assertEqual(sent[invite][0], 'b')
        self.assertLess(invite, challenge)

    def test_battle_that_is_not_invite_only_aborts_before_play(self):
        _, _, evidence, run = self.run_challenge(False)
        with self.assertRaisesRegex(RuntimeError, 'not invite-only'):
            run()
        self.assertEqual(evidence, ['b1-not-invite-only'])

    def test_uses_the_command_showdown_still_honours(self):
        # pokemon-showdown 0.11.11 turned /ionext into an error message; only /inviteonlynext sets the battle invite-only.
        self.assertEqual(load()['INVITE_ONLY'], '/inviteonlynext')

    def test_join_verdict_reads_showdown_answer_for_that_room(self):
        verdict = load()['join_verdict']
        room = 'battle-gen9uu-1-abc123pw'
        refused = 'a' + json.dumps([f'>{room}\n|noinit|joinfailed|The room "{room}" is invite-only, and you haven\'t been invited.'])
        joined = 'a' + json.dumps([f'>{room}\n|init|battle\n|title|testa vs. testb'])
        other = 'a' + json.dumps(['>battle-gen9uu-2-zzzpw\n|init|battle'])
        self.assertEqual(verdict([other, refused], room)[0], 'refused')
        self.assertIn('invite-only', verdict([refused], room)[1])
        self.assertEqual(verdict([other, joined], room)[0], 'joined')
        self.assertEqual(verdict(['o', other, 'h'], room), ('no answer', ''))


if __name__ == '__main__':
    unittest.main()
