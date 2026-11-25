"""Small stdlib JSONL transport to a private shared worker (no model imports)."""
import argparse
import json
import socket
import sys
from socket import SHUT_WR
from urllib.parse import urlsplit

FRAME = 262144  # largest frame either way, newline excluded


def read_frame(reader, what):
    """One newline-terminated frame from a buffered reader; a closed or oversize stream raises."""
    line = reader.readline(FRAME + 1)
    if not line.endswith(b"\n"):
        raise RuntimeError(f"Shared worker closed or oversize {what}")
    return line


def relay(sock, hello, frames, out):
    """Handshake, then one complete request and one buffered reply per input frame."""
    with sock.makefile("rb") as reader:  # buffered: one recv per chunk, not per byte
        sock.sendall((json.dumps(hello) + "\n").encode())
        ready = json.loads(read_frame(reader, "handshake"))
        if ready != {"ready": True}:
            raise RuntimeError(ready)
        for line in frames:
            if len(line) > FRAME:
                raise ValueError("Oversize worker frame")
            sock.sendall(line)  # a short send never truncates a frame
            out.write(read_frame(reader, "reply"))
            out.flush()
        # Every reply is in. Half-close and read to the worker's EOF before closing, so the worker sees an orderly end of
        # stream: closing a socket that still holds unread bytes sends a reset, which the worker would read as a failed
        # session (Windows loopback, WinError 64). A failure here no longer affects the finished game.
        try:
            sock.shutdown(SHUT_WR)
            while reader.read(FRAME):
                pass
        except OSError:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket",required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--game",required=True)
    p.add_argument("--side",choices=["p1","p2"],required=True)
    p.add_argument("--team-file",required=True)
    p.add_argument("--model",default="G0")
    p.add_argument("--temperature",type=float,default=1.)
    p.add_argument("--policy-id",default="metamon:Kakuna:epoch34")
    a = p.parse_args()
    endpoint=urlsplit(a.socket) if a.socket.startswith('tcp://') else None
    if endpoint and (endpoint.hostname!='127.0.0.1' or not endpoint.username or not endpoint.port):
        raise ValueError('Authenticated loopback worker endpoint required')
    with socket.socket(socket.AF_INET if endpoint else socket.AF_UNIX,socket.SOCK_STREAM) as sock:
        sock.connect((endpoint.hostname,endpoint.port) if endpoint else a.socket)
        relay(sock, vars(a), sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
