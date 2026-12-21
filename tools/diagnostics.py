"""Reconstruct the VAM diagnostic inputs from the compact archive."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, help="VAM method directory with full session states")
    parser.add_argument("--out", type=Path, default=ROOT / "results/diagnostics")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        source = args.fresh or Path(tmp)
        if not args.fresh:
            base = ROOT / "data/vam"
            latent = json.loads((base / "latent.json").read_text())
            with (base / "pairs.csv").open() as f:
                rows = list(csv.DictReader(f))
            for session, initial in latent.items():
                passenger = session.split("_")[0].capitalize()
                path = source / "passengers" / passenger / "sessions" / session
                path.mkdir(parents=True)
                comparisons = [{"delta_reward_features": json.loads(r["delta_reward_features"])}
                               for r in rows if r["session"] == session]
                if len(comparisons) != 256:
                    raise ValueError(session)
                state = dict(passenger_name=passenger, session_name=session,
                             learnable_weight_names=["speed", "sickness", "acceleration"],
                             posterior_comparisons=comparisons, last_latent_sample=initial)
                (path / "session_state.json").write_text(json.dumps(state))
        subprocess.run([sys.executable, ROOT / "tools/mcmc_proposal_sensitivity.py",
                        "--experiment-root", source, "--feature-set", "auto", "--sigmas", "0.3",
                        "--chains", "4", "--burn-in", "2000", "--samples", "4000", "--thin", "2",
                        "--prior-mean", "0", "--prior-std", "1", "--seed", "20260729",
                        "--output-dir", args.out], check=True)
    if not args.fresh:
        with (args.out / "mcmc_proposal_sensitivity_by_session.csv").open() as f:
            rows = list(csv.DictReader(f))
        worst = max(float(r["rhat_max"]) for r in rows)
        minimum = min(float(r["ess_min"]) for r in rows)
        if len(rows) != 9 or round(worst, 4) != 1.0048 or round(minimum) != 492:
            raise ValueError((len(rows), worst, minimum))
        print("Archived VAM diagnostics match at paper precision.")


if __name__ == "__main__":
    main()
