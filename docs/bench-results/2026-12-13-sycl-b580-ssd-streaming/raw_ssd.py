#!/usr/bin/env python3
"""F7 raw SSD probes on the PLE file: 200 x 2.58 MB random reads (O_DIRECT, buffered
fallback with DONTNEED), plus a supplemental 4 KiB random-read burst (QD1 and QD32)
because --ple-io direct issues page-sized reads per PLE row.
"""
import json
import mmap
import os
import pathlib
import random
import statistics
import time

PLE = "/mnt/500GB/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-PLE-Q8_0.gguf"
OUT = pathlib.Path("/tmp/opencode/f7")
SIZE = os.stat(PLE).st_size
BIG = 2_580_480          # 2.58 MB, 630 x 4 KiB
BIG_N = 200
SMALL = 4096
SMALL_N = 2000


def align_buf(n):
    return mmap.mmap(-1, n)  # page-aligned, writable


def direct_ok(fd, size):
    buf = align_buf(size)
    try:
        os.preadv(fd, [buf], 0)
        return buf, True
    except OSError as e:
        print("O_DIRECT read failed:", e)
        buf.close()
        return None, False


def read_direct(fd, buf, off, size):
    os.preadv(fd, [buf], off)


def read_buffered_dontneed(fd, buf, off, size):
    os.preadv(fd, [buf], off)
    os.posix_fadvise(fd, off, size, os.POSIX_FADV_DONTNEED)


def sequential(fd, direct, name, total=1 << 30, block=4 << 20):
    """1 GiB sequential, 4 MiB blocks (the brief's dd test; uutils dd 0.10.0 cannot
    O_DIRECT - its buffer is 16-byte aligned, not 4 KiB - so this is the equivalent)."""
    buf = align_buf(block)
    t0 = time.monotonic()
    off = 0
    try:
        while off < total:
            if direct:
                read_direct(fd, buf, off, block)
            else:
                read_buffered_dontneed(fd, buf, off, block)
            off += block
    finally:
        buf.close()
    wall = time.monotonic() - t0
    return {"kind": f"sequential_{name}", "direct": direct, "bytes": total,
            "wall_s": round(wall, 3), "MB_s": round(total / wall / 1e6, 1)}


def big_random(fd, direct):
    rng = random.Random(20261213)
    offsets = []
    for _ in range(BIG_N):
        off = rng.randrange(0, SIZE - BIG) // 4096 * 4096
        offsets.append(off)
    buf = align_buf(BIG)
    times = []
    try:
        for off in offsets:
            t0 = time.monotonic()
            if direct:
                read_direct(fd, buf, off, BIG)
            else:
                read_buffered_dontneed(fd, buf, off, BIG)
            times.append(time.monotonic() - t0)
    finally:
        buf.close()
    total = BIG_N * BIG
    wall = sum(times)
    mbs = total / wall / 1e6
    p = sorted(times)
    def pct(q):
        return p[min(len(p) - 1, int(q * len(p)))] * 1e6
    return {
        "kind": "random_2.58MB",
        "direct": direct,
        "reads": BIG_N,
        "bytes": total,
        "wall_s": round(wall, 3),
        "MB_s": round(mbs, 1),
        "us_mean": round(statistics.mean(times) * 1e6, 1),
        "us_p50": round(pct(0.50), 1),
        "us_p95": round(pct(0.95), 1),
    }


def small_random(fd, direct, qd):
    rng = random.Random(20261214)
    offsets = [rng.randrange(0, SIZE - SMALL) // 4096 * 4096 for _ in range(SMALL_N)]
    bufs = [align_buf(SMALL) for _ in range(qd)]
    t0 = time.monotonic()
    try:
        for i in range(0, SMALL_N, qd):
            batch = offsets[i:i + qd]
            # Python has no io_uring here; issue QD reads from QD threads for an
            # approximate queue-depth probe on the AHCI device (max QD 32).
            import threading
            errs = []
            def one(buf, off):
                try:
                    if direct:
                        os.preadv(fd, [buf], off)
                    else:
                        os.preadv(fd, [buf], off)
                        os.posix_fadvise(fd, off, SMALL, os.POSIX_FADV_DONTNEED)
                except OSError as e:
                    errs.append(e)
            ths = [threading.Thread(target=one, args=(bufs[j], batch[j])) for j in range(len(batch))]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            if errs:
                raise errs[0]
    finally:
        for b in bufs:
            b.close()
    wall = time.monotonic() - t0
    return {
        "kind": "random_4KiB",
        "direct": direct,
        "qd": qd,
        "reads": SMALL_N,
        "bytes": SMALL_N * SMALL,
        "wall_s": round(wall, 3),
        "MB_s": round(SMALL_N * SMALL / wall / 1e6, 1),
        "IOPS": round(SMALL_N / wall),
        "us_per_read_mean": round(wall / SMALL_N * 1e6, 1),
    }


def main():
    res = {"file": PLE, "file_bytes": SIZE}
    fd = os.open(PLE, os.O_RDONLY | os.O_DIRECT)
    probe = align_buf(SMALL)
    try:
        os.preadv(fd, [probe], 0)
        direct = True
    except OSError as e:
        print("O_DIRECT unavailable:", e)
        direct = False
    finally:
        probe.close()
        os.close(fd)

    fd = os.open(PLE, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    try:
        res["seq_direct_1"] = sequential(fd, direct, "direct_1")
        print(json.dumps(res["seq_direct_1"]))
        res["seq_direct_2"] = sequential(fd, direct, "direct_2")
        print(json.dumps(res["seq_direct_2"]))
        res["big"] = big_random(fd, direct)
        print(json.dumps(res["big"]))
        res["small_qd1"] = small_random(fd, direct, 1)
        print(json.dumps(res["small_qd1"]))
        res["small_qd32"] = small_random(fd, direct, 32)
        print(json.dumps(res["small_qd32"]))
    finally:
        os.close(fd)
    (OUT / "raw-ssd-random.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
