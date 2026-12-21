"""Build the simulator and run fresh, isolated experiments."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES = {"low": (9.5, 86.2), "mid": (10.8, 27.2), "high": (41.5, 58.4)}
SCENARIOS = {p.lower() + "_" + s: (p, *kt)
             for p in ("Alice", "Bob", "Zoey") for s, kt in PROFILES.items()}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("vam", "va", "vm", "all"))
    parser.add_argument("--session", choices=list(SCENARIOS))
    parser.add_argument("--runs", type=int, choices=range(8, 257, 8), metavar="8..256", default=256)
    parser.add_argument("--batch-size", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    build = args.build.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = (args.out or ROOT / "experiments" / stamp).resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    subprocess.run(["cmake", "-S", ROOT, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    "-DBUILD_TESTING=ON"], check=True)
    subprocess.run(["cmake", "--build", build, "--clean-first", "--config", "Release", "-j", "4"], check=True)
    subprocess.run(["ctest", "--test-dir", build, "-C", "Release", "--output-on-failure"], check=True)
    binary = build / "thesis_sim"
    if not binary.exists() and (build / "Release/thesis_sim").exists():
        binary = build / "Release/thesis_sim"
    config = ROOT / "config.json"
    out.mkdir(parents=True, exist_ok=False)
    methods = ("vam", "va", "vm") if args.method == "all" else (args.method,)
    files = [ROOT / "CMakeLists.txt", config] + sorted(
        p for p in (ROOT / "cpp").rglob("*") if p.suffix in (".cpp", ".hpp"))
    files += sorted((ROOT / "tools").glob("*.py"))
    manifest = {"started_utc": stamp, "binary_sha256": digest(binary),
                "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in files},
                "commands": [], "complete": False}

    def record():
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for method in methods:
        target = out / method
        for session, (passenger, k1, t1) in SCENARIOS.items():
            if args.session and session != args.session:
                continue
            cmd = [str(binary), "--config", str(config), "--method", method,
                   "--passenger", passenger, "--session-name", session,
                   "--k1", str(k1), "--t1", str(t1), "--duration", "60",
                   "--runs", str(args.runs), "--batch-size", str(args.batch_size),
                   "--preference-interval", "8", "--evaluation-runs", "4",
                   "--experiment-root", str(target), "--no-progress"]
            if digest(binary) != manifest["binary_sha256"] or digest(config) != manifest["source_sha256"]["config.json"]:
                raise RuntimeError("Executable or configuration changed during the run")
            manifest["commands"].append(cmd)
            record()
            print(method, session, target, flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
        subprocess.run([sys.executable, ROOT / "tools/analyze_experiment.py",
                        "--experiment-root", target], env=dict(os.environ, MPLBACKEND="Agg"), check=True)
    manifest["complete"] = True
    record()
    print(out)


if __name__ == "__main__":
    main()
