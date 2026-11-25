"""The seat client's socket transport, end to end through main() against a real local socket.

Why it matters: every seat decision crosses this client twice. An unbuffered reader paid one system call per reply
byte (a 4 KiB reply cost about 4,096 reads), a raw socket write could silently drop the tail of a frame when the kernel
accepted only part of it (the worker then waits forever and the game fails), and the handshake read had no bound.
A disconnect must still fail loudly rather than end the game as if it were complete.
"""
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_client  # noqa: E402

HELLO_KEYS = {"socket", "seed", "game", "side", "team_file", "model", "temperature", "policy_id"}


class CountingSocket(socket.socket):
    """A real socket that counts reads and, optionally, accepts at most `short` bytes per raw send."""
    reads, short = 0, None

    def recv_into(self, *args, **kwargs):
        CountingSocket.reads += 1
        return super().recv_into(*args, **kwargs)

    def send(self, data, flags=0):
        if CountingSocket.short is not None:
            data = bytes(data)[:CountingSocket.short]
        return super().send(data, flags)


class Server:
    """One-connection scripted worker on a Unix socket; records exactly what the client sent."""
    def __init__(self, path, script):
        self.received, self.error = [], None
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(path)
        self.listener.listen(1)
        self.thread = threading.Thread(target=self.run, args=(script,), daemon=True)
        self.thread.start()

    def run(self, script):
        conn, _ = self.listener.accept()
        conn.settimeout(3)
        stream = conn.makefile("rb")
        try:
            script(conn, self.read_line(stream))
        except Exception as error:  # surfaced by the test through self.error
            self.error = error
        finally:
            stream.close()
            conn.close()

    def read_line(self, stream):
        def read():
            line = stream.readline()
            self.received.append(line)
            return line
        return read


class Transport(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="bc")
        self.path = os.path.join(self.dir, "s")
        CountingSocket.reads, CountingSocket.short = 0, None

    def tearDown(self):
        if os.path.exists(self.path):os.unlink(self.path)
        os.rmdir(self.dir)

    def run_client(self, script, frames=()):
        server = Server(self.path, script)
        out = io.BytesIO()
        argv = ["batch_client.py", "--socket", self.path, "--seed", "7", "--game", "g1", "--side", "p1", "--team-file", "t"]
        fake = SimpleNamespace(AF_UNIX=socket.AF_UNIX, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM,
                               socket=CountingSocket)
        stdin = SimpleNamespace(buffer=io.BytesIO(b"".join(frames)))
        stdout = SimpleNamespace(buffer=out)
        error = None
        with mock.patch.object(batch_client, "socket", fake), mock.patch.object(sys, "argv", argv), \
                mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", stdout):
            try:
                batch_client.main()
            except Exception as e:
                error = e
        server.thread.join(5)
        self.assertFalse(server.thread.is_alive(), "server never finished")
        server.listener.close()
        return out.getvalue(), server, error

    def test_a_large_reply_is_read_in_a_few_buffered_reads_not_one_per_byte(self):
        reply = json.dumps({"id": 1, "pad": "x" * 4096}).encode() + b"\n"
        def script(conn, read):
            read(); conn.sendall(b'{"ready": true}\n')
            read(); conn.sendall(reply)
        out, server, error = self.run_client(script, [b'{"id": 1}\n'])
        self.assertIsNone(error)
        self.assertEqual(out, reply)
        self.assertLessEqual(CountingSocket.reads, 8)

    def test_a_short_kernel_send_never_truncates_the_handshake_or_a_frame(self):
        CountingSocket.short = 7
        frame = json.dumps({"id": 1, "op": "propose", "pad": "y" * 1000}).encode() + b"\n"
        def script(conn, read):
            hello = read()
            if not hello.endswith(b"\n"):return
            conn.sendall(b'{"ready": true}\n')
            if read() == frame:conn.sendall(b'{"id": 1, "ok": true}\n')
        out, server, error = self.run_client(script, [frame])
        self.assertIsNone(server.error)
        self.assertEqual(set(json.loads(server.received[0])), HELLO_KEYS)
        self.assertEqual(server.received[1], frame)
        self.assertIsNone(error)
        self.assertEqual(out, b'{"id": 1, "ok": true}\n')

    def test_the_handshake_read_is_bounded(self):
        def script(conn, read):
            read(); conn.sendall(b"z" * 300000)
        out, _, error = self.run_client(script)
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("handshake", str(error))
        self.assertEqual(out, b"")

    def test_fragmented_replies_are_reassembled_exactly(self):
        replies = [json.dumps({"id": i, "v": "w" * (37 * i)}).encode() + b"\n" for i in (1, 2, 3)]
        def script(conn, read):
            read(); conn.sendall(b'{"ready": true}\n')
            for reply in replies:
                read()
                for i in range(0, len(reply), 5):conn.sendall(reply[i:i + 5])
        out, _, error = self.run_client(script, [b'{"id": %d}\n' % i for i in (1, 2, 3)])
        self.assertIsNone(error)
        self.assertEqual(out, b"".join(replies))

    def test_a_worker_that_disconnects_mid_session_fails_loudly(self):
        def script(conn, read):
            read(); conn.sendall(b'{"ready": true}\n')
            read(); conn.sendall(b'{"id": 1, "ok"')  # partial reply, then close
        out, _, error = self.run_client(script, [b'{"id": 1}\n', b'{"id": 2}\n'])
        self.assertIsInstance(error, RuntimeError)
        self.assertIn("closed", str(error))
        self.assertEqual(out, b"")

    def test_oversize_outgoing_frame_is_refused_before_sending_and_the_connection_closes(self):
        def script(conn, read):
            read(); conn.sendall(b'{"ready": true}\n')
            read()
        _, server, error = self.run_client(script, [b"a" * 262145 + b"\n"])
        self.assertIsInstance(error, ValueError)
        self.assertEqual(server.received[1:], [b""])

    def test_a_finished_session_ends_with_an_orderly_close_not_a_reset(self):
        # The worker sees end of stream after the last reply even when bytes arrive after it: the client half-closes and
        # drains. A client that just closes with those bytes unread sends a reset, which the worker counted as a failed
        # session although the game had ended (WinError 64 on Windows loopback).
        import time
        def script(conn, read):
            read(); conn.sendall(b'{"ready": true}\n')
            read(); conn.sendall(b'{"id": 1, "ok": true}\n')
            time.sleep(0.3); conn.sendall(b'{"late": true}\n')
            time.sleep(0.3); read()
        out, server, error = self.run_client(script, [b'{"id": 1}\n'])
        self.assertIsNone(error)
        self.assertEqual(out, b'{"id": 1, "ok": true}\n')
        self.assertIsNone(server.error, "the worker saw a reset, not an orderly close")
        self.assertEqual(server.received[-1], b"")


if __name__ == "__main__":
    unittest.main()
