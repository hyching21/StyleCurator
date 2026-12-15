"""Claim a busy GPU and wait until enough memory is free, then exit (releasing the claim).

Holds as much memory as fits (up to --hold GB) and keeps the GPU busy with matmuls, so jobs that yield
to other users (e.g. a friend's script that steps aside when someone else uses the card) notice us.
Exits 0 as soon as (free memory + what we hold) >= --need GB, or 1 after --timeout minutes.
Run it with CUDA_VISIBLE_DEVICES=<gpu>; experiments/run_jobs.sh calls it when CLAIM=1.
"""
import argparse
import sys
import time

import torch


def main(a):
    gb = 2**30
    try:
        free, total = torch.cuda.mem_get_info()
        held = int(max(min(a.hold * gb, free - 0.8 * gb), 0.25 * gb))
        buf = torch.empty(held, dtype=torch.uint8, device="cuda")  # noqa: F841 (kept alive on purpose)
        x = torch.randn(2048, 2048, device="cuda")
    except RuntimeError as e:  # GPU so full that even the CUDA context does not fit -> caller retries
        print(f"[claim] cannot even start on this GPU ({str(e).splitlines()[0]}), retrying", flush=True)
        return 2
    print(f"[claim] holding {held / gb:.1f} GB, waiting for {a.need} GB free (total {total / gb:.1f} GB)", flush=True)
    t0, last = time.time(), 0.0
    while time.time() - t0 < a.timeout * 60:
        for _ in range(50):
            x = (x @ x).clamp_(-1, 1)
        torch.cuda.synchronize()
        free, _ = torch.cuda.mem_get_info()
        if (free + held) / gb >= a.need:
            print(f"[claim] {(free + held) / gb:.1f} GB available after {(time.time() - t0) / 60:.1f} min -> go", flush=True)
            return 0
        if time.time() - last > 300:
            print(f"[claim] still waiting: {(free + held) / gb:.1f} GB available", flush=True)
            last = time.time()
    print("[claim] timeout", flush=True)
    return 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--need", type=float, default=14.0, help="GB that must be available before releasing")
    p.add_argument("--hold", type=float, default=4.0, help="max GB to hold while waiting")
    p.add_argument("--timeout", type=float, default=120.0, help="minutes")
    sys.exit(main(p.parse_args()))
