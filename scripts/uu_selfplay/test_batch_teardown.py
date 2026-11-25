"""The shared worker's reading of a reset at session teardown (batch_server.reset_after_terminal).

Why it matters: a seat client on Windows loopback can reset instead of closing once its game has ended. The server
counted that as a failed session, and a failed session fails its whole collection stage although every game completed
(several collection lanes were lost this way). A reset after the terminal frame, with no decision pending, is a closed connection;
a reset before the end, or with a decision still pending, is still a failure.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_server  # noqa: E402


def session(terminal, pending=None):
    return SimpleNamespace(decoder=SimpleNamespace(terminal=terminal), pending=pending)


class ResetAtTeardown(unittest.TestCase):
    def test_a_reset_after_the_terminal_frame_is_a_closed_connection(self):
        for error in (ConnectionResetError(64, "The specified network name is no longer available"), ConnectionAbortedError(), BrokenPipeError()):
            self.assertTrue(batch_server.reset_after_terminal(error, session(terminal=True)), error)

    def test_a_reset_before_the_end_or_with_a_pending_decision_is_still_a_failure(self):
        self.assertFalse(batch_server.reset_after_terminal(ConnectionResetError(), session(terminal=False)))
        self.assertFalse(batch_server.reset_after_terminal(ConnectionResetError(), session(terminal=True, pending={"id": 3})))
        self.assertFalse(batch_server.reset_after_terminal(ConnectionResetError(), None))

    def test_other_errors_are_never_excused(self):
        for error in (TimeoutError(), ValueError("Duplicate session or session limit"), RuntimeError("protocol")):
            self.assertFalse(batch_server.reset_after_terminal(error, session(terminal=True)), error)


if __name__ == "__main__":
    unittest.main()
