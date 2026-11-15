"""No-emulator check of tools/state_build_diff.py (PROJECT_STATUS 4bd)."""
import os
import struct
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import state_build_diff as sbd  # noqa: E402


def _state(path, chunk_payloads):
    """A minimal savestate: 32-byte header, zlib body of (id, size, bytes) chunks + 4-byte tail."""
    body = b"".join(struct.pack("<II", cid, len(b)) + b for cid, b in chunk_payloads) + b"\0\0\0\0"
    with open(path, "wb") as f:
        f.write(b"H" * 32 + zlib.compress(body))


def test_identical_files_report_zero(tmp_path):
    a, b = tmp_path / "a.ds1", tmp_path / "b.ds1"
    payload = [(4, bytes(range(16))), (61, b"xyz1"), (130, b"abcd")]
    _state(a, payload)
    _state(b, payload)
    total, ca = sbd.chunks(str(a))
    _, cb = sbd.chunks(str(b))
    assert ca == cb and total > 0


def test_differing_bytes_are_counted_per_chunk(tmp_path):
    a, b = tmp_path / "a.ds1", tmp_path / "b.ds1"
    _state(a, [(4, bytes(16)), (61, b"xxxx")])
    _state(b, [(4, bytes(15) + b"\1"), (61, b"xxxx")])
    _, ca = sbd.chunks(str(a))
    _, cb = sbd.chunks(str(b))
    assert sbd.diff_bytes(ca[4], cb[4]) == 1
    assert sbd.diff_bytes(ca[61], cb[61]) == 0
    assert sbd.diff_bytes(b"ab", b"abc") == 1       # a length difference counts
