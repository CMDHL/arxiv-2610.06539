"""Replay all 864 posterior updates with the archived C++ sampler."""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def check(job):
    method, session, binary, rows, weights = job
    data = "".join(" ".join(map(str, json.loads(r["delta_reward_features"]))) + "\n"
                   for r in rows if r["session"] == session)
    out = subprocess.run([binary, ROOT / "config.json", method], input=data,
                         text=True, check=True, capture_output=True)
    values = np.array([line.split() for line in out.stdout.splitlines()], dtype=float)
    keys = ["w_speed", "w_sickness", "w_acceleration", "mcmc_acceptance_rate"]
    ref = np.array([[r[k] for k in keys] for r in weights
                    if r["session"] == session and int(r["update"]) > 0], dtype=float)
    if values.shape != (32, 4) or ref.shape != values.shape:
        raise ValueError((method, session, values.shape, ref.shape))
    error = np.abs(values - ref).max(axis=1)
    return method, session, int((error <= 1e-10).sum()), error.max()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/replay")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    jobs = []
    for method in ("vam", "va", "vm"):
        base = ROOT / "data" / method
        with (base / "pairs.csv").open() as f:
            rows = list(csv.DictReader(f))
        with (base / "weights_by_update.csv").open() as f:
            weights = list(csv.DictReader(f))
        for session in sorted({r["session"] for r in rows}):
            jobs.append((method, session, args.binary.resolve(), rows, weights))
    matches = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for method, session, count, maximum in pool.map(check, jobs):
            print(f"{method} {session:11} {count:2}/32  max abs error {maximum:.3g}", flush=True)
            matches += count
    print(f"{matches}/864 updates match within 1e-10.")
    if matches != 864:
        raise SystemExit("Check the C++ standard library (use libc++), build and data.")


if __name__ == "__main__":
    main()
