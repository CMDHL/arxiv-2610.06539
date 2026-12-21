"""Compare a small closed-loop run with archived traces at recorded precision."""
import argparse
import csv
import hashlib
import json
import subprocess
from itertools import zip_longest
from pathlib import Path

from run import ROOT, digest

DATA = ROOT / "data"
METHODS = ("vam", "va", "vm")
FIXED = (("vam", "bob_high", 20250872, 18), ("vam", "zoey_high", 20250777, 6),
         ("vm", "alice_high", 30300000, 20))
WEIGHTS = ("speed", "sickness", "acceleration", "ttc")


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text())


def weights(method, session, version):
    row, = (r for r in records(DATA / method / "weights_by_update.csv")
            if r["session"] == session and int(r["update"]) == version)
    return row


def run(binary, out, first):
    out.mkdir(parents=True, exist_ok=False)
    config = ROOT / "config.json"
    manifest = {"binary_sha256": digest(binary), "config_sha256": digest(config),
                "first_only": first, "complete": False}
    log = out / "manifest.json"
    log.write_text(json.dumps(manifest, indent=2) + "\n")

    def launch(method, session, target, cfg, args):
        print("Running", method, session, flush=True)
        subprocess.run([binary, "--config", cfg, "--method", method, "--passenger",
                        session.split("_")[0].title(), "--session-name", session,
                        "--k1", "41.5", "--t1", "58.4", "--duration", "60",
                        "--experiment-root", target, "--no-progress", *args],
                       cwd=out, check=True)

    for method in METHODS:
        launch(method, "alice_high", out / method, config,
               ["--runs", "1" if first else "8", "--batch-size", "4",
                "--preference-interval", "8", "--evaluation-runs", "0" if first else "1"])
    if not first:
        # CLI normalizes once, as in config_for_next_run after a learned update.
        # A new learning session would normalize the weights again.
        fixed = out / "fixed.json"
        cfg = read(config)
        cfg["preference_alignment"]["enabled"] = False
        fixed.write_text(json.dumps(cfg))
        for method, session, seed, version in FIXED:
            row = weights(method, session, version)
            args = ["--seed", str(seed), "--runs", "1", "--evaluation-runs", "0"]
            for k in WEIGHTS:
                args.extend(["--w-" + k, row["w_" + k]])
            launch(method, session, out / "fixed" / session, fixed, args)
    if digest(binary) != manifest["binary_sha256"] or digest(config) != manifest["config_sha256"]:
        raise RuntimeError("Executable or configuration changed during the run")
    manifest["complete"] = True
    log.write_text(json.dumps(manifest, indent=2) + "\n")


def frames(path):
    rows = records(path)
    for row in rows:
        del row["mpc_solve_time_s"]
    return rows


def fingerprints(folder):
    # Include CSV column names and order. Keep empty strings, signs and decimals.
    payload = json.dumps(frames(folder / "simulation_log.csv"), separators=(",", ":"))
    npc = (folder / "npc_log.csv").read_bytes()
    scene = (folder / "npc_metadata.json").read_bytes() + b"\n" + npc.splitlines()[1]
    return {"simulation": hashlib.sha256(payload.encode()).hexdigest(),
            "initial_traffic": hashlib.sha256(scene).hexdigest(),
            "npc": hashlib.sha256(npc).hexdigest(),
            "mpc": digest(folder / "mpc_trajectory_log.csv")}


def first_difference(reference, actual):
    for i, (a, b) in enumerate(zip_longest(frames(reference), frames(actual))):
        if a is None or b is None:
            return f"length differs at row {i}"
        if list(a) != list(b):
            return "different columns"
        for k in a:
            if a[k] != b[k]:
                return f"t={a['time_s']} s, {k}, archived {a[k]!r}, observed {b[k]!r}"
    return "no difference"


def update_matches(method, runs):
    ids = {}
    update = None
    for seed in range(20250722, 20250730):
        folder = runs[method, "alice_high", seed, 0]
        pref = read(folder / "preference_alignment.json")
        if not pref["eligible_for_learning"]:
            return False
        ids[pref["trajectory"]["trajectory_id"]] = seed
        if pref["applied"]:
            if seed != 20250729:
                return False
            update = pref
    if update is None:
        return False
    pairs = [r for r in records(DATA / method / "pairs.csv")
             if r["session"] == "alice_high" and r["update"] == "1"]
    if len(pairs) != len(update["sampled_pairs"]) or len(pairs) != 8:
        return False
    for ref, pair in zip(pairs, update["sampled_pairs"]):
        for role in ("left", "right", "preferred"):
            if ids[pair[role + "_trajectory_id"]] != int(ref[role + "_seed"]):
                return False
        if pair["delta_reward_features"] != json.loads(ref["delta_reward_features"]):
            return False
    row = weights(method, "alice_high", 1)
    return (all(update["weights_after"][k] == float(row["w_" + k]) for k in WEIGHTS)
            and update["mcmc"]["acceptance_rate"] == float(row["mcmc_acceptance_rate"]))


def check(out, first):
    runs = {}
    for method in METHODS:
        for path in (out / method).rglob("run_config.json"):
            cfg = read(path)
            launch = cfg["launch"]
            key = (cfg["method"], launch["session_name"], launch["traffic_seed"],
                   launch["weight_version"])
            if key in runs:
                raise ValueError(f"Duplicate run {key}")
            runs[key] = path.parent
    if not first:
        for key in FIXED:
            path, = (out / "fixed" / key[1]).rglob("run_config.json")
            cfg = read(path)
            launch = cfg["launch"]
            if (cfg["method"], launch["session_name"], launch["traffic_seed"]) != key[:3]:
                raise ValueError(f"Unexpected fixed run for {key}")
            runs[key] = path.parent

    matches = total = 0
    for ref in records(DATA / "closed_loop.csv"):
        method, session, seed = ref["method"], ref["session"], int(ref["seed"])
        if first and seed != 20250722:
            continue
        key = method, session, seed, int(ref["version"])
        folder = runs[key]
        actual = fingerprints(folder)
        differences = [k for k in actual if actual[k] != ref[k]]
        total += 1
        matches += not differences
        if differences or seed == 20250722 or key in FIXED:
            summary = read(folder / "experiment_summary.json")
            metrics = summary["metrics"]
            print(*key, metrics["total_time_s"], "s", summary["terminal_state"],
                  f"{metrics['mean_speed_mps']:.9f} m/s", differences or "match")
            trace = DATA / "traces" / f"{method}_{session}_{seed}.csv"
            if "simulation" in differences and trace.exists():
                print("  First logged difference", first_difference(trace, folder / "simulation_log.csv"))
    print(f"{matches}/{total} archived trace sets match, excluding solve time.")
    ok = matches == total == (3 if first else 33)
    if not first:
        for method in METHODS:
            same = update_matches(method, runs)
            print(method, "first pairs and posterior", "match" if same else "differ")
            ok &= same
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/thesis_sim")
    parser.add_argument("--first", action="store_true", help="Only seed 20250722 in each method")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New directory for this executable")
    mode.add_argument("--check", type=Path, help="Check existing output without running the simulator")
    args = parser.parse_args()
    if args.out:
        run(args.binary.resolve(), args.out.resolve(), args.first)
    if not check(args.out or args.check, args.first):
        raise SystemExit("Closed-loop differences detected.")


if __name__ == "__main__":
    main()
