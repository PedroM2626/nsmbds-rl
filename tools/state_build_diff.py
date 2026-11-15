"""Compare two independent builds of the same ROM-built savestates (4bd).

  .venv\\Scripts\\python.exe tools\\state_build_diff.py DIR_A DIR_B [--out evals\\state_build_determinism.json]

Both directories hold <course>.ds1 files made by tools/make_states.py. For each
course it reports the decompressed bytes that differ, the savestate chunks they
fall in, and the main-RAM words (0x02000000..0x02400000) that differ, so the
statement "the builds are identical" is a number, not a claim.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

MAIN_RAM_CHUNK = 4        # the memory chunk of DeSmuME's savestate (id 4)


def chunks(path):
    data = zlib.decompress(open(path, "rb").read()[32:])
    out, i = {}, 0
    while i + 8 < len(data) - 4:
        cid, size = struct.unpack("<II", data[i:i + 8])
        out[cid] = data[i + 8:i + 8 + size]
        i += 8 + size
    return len(data), out


def diff_bytes(x, y):
    n = min(len(x), len(y))
    return sum(a != b for a, b in zip(x[:n], y[:n])) + abs(len(x) - len(y))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out")
    args = ap.parse_args()
    rows = {}
    for f in sorted(os.listdir(args.a)):
        if not f.endswith(".ds1") or not os.path.exists(os.path.join(args.b, f)):
            continue
        course = f[:-4]
        ta, ca = chunks(os.path.join(args.a, f))
        tb, cb = chunks(os.path.join(args.b, f))
        per = {str(c): diff_bytes(ca[c], cb.get(c, b"")) for c in ca if ca[c] != cb.get(c)}
        ram_a, ram_b = ca.get(MAIN_RAM_CHUNK, b""), cb.get(MAIN_RAM_CHUNK, b"")
        words = sum(ram_a[i:i + 4] != ram_b[i:i + 4] for i in range(0, min(len(ram_a), len(ram_b)), 4))
        total = sum(per.values())
        rows[course] = {"bytes_total": ta, "bytes_differing": total, "chunks_differing": per,
                        "main_ram_words_differing": words, "files_identical": total == 0}
        print(f"{course:9s} differing bytes {total:8d} of {ta}; chunks {sorted(per, key=int)}; "
              f"main-RAM words {words}")
    if args.out:
        from eval_provenance import collect
        import paths
        out = {"schema": 1, "a": args.a.replace("\\", "/"), "b": args.b.replace("\\", "/"), "courses": rows,
               "provenance": collect(rom=paths.ROM_REL, state=None)}
        json.dump(out, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
