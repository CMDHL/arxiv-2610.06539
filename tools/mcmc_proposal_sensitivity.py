#!/usr/bin/env python3
"""Offline random-walk Metropolis proposal-scale sensitivity analysis.

This script reuses the posterior comparisons saved by the thesis simulator in
`session_state.json`; it DOES NOT rerun any vehicle simulations.

For each passenger/session and proposal standard deviation, it samples the
same posterior target used by the C++ preference learner:
  latent ~ N(prior_mean, prior_std^2 I)
  w = softmax(latent)
  P(preference | w, delta) = sigmoid(w^T delta)

It reports acceptance rate, Gelman-Rubin R-hat, a conservative autocorrelation
ESS estimate, and posterior mean weights. Seeds are deterministic so the
analysis is exactly reproducible on the same NumPy version/platform to normal
floating-point tolerance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

WEIGHT_NAMES_5 = ("speed", "sickness", "acceleration", "headway", "ttc")
WEIGHT_NAMES_3_FIXED_TTC = ("speed", "sickness", "acceleration")
FEATURE_SETS_3 = {
    "vam": ((0, 1, 2), ("speed", "sickness", "acceleration")),
    "va": ((0, 2), ("speed", "acceleration")),
    "vm": ((0, 1), ("speed", "sickness")),
}
WEIGHT_NAMES_4_LEGACY = ("speed", "sickness", "acceleration", "headway")
WEIGHT_NAMES_4_CURRENT = ("speed", "sickness", "acceleration", "ttc")


def softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def log_posterior(latent: np.ndarray, deltas: np.ndarray,
                  prior_mean: float, prior_std: float) -> float:
    centered = (latent - prior_mean) / prior_std
    value = -0.5 * float(np.dot(centered, centered))
    w = softmax(latent)
    z = deltas @ w
    # log(sigmoid(z)) = -log(1 + exp(-z)), evaluated stably.
    value -= float(np.logaddexp(0.0, -z).sum())
    return value


def stable_seed(base_seed: int, session: str, sigma: float, chain: int) -> int:
    payload = f"{base_seed}|{session}|{sigma:.12g}|{chain}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def run_chain(
    deltas: np.ndarray,
    sigma: float,
    initial: np.ndarray,
    seed: int,
    *,
    burn_in: int,
    samples: int,
    thin: int,
    prior_mean: float,
    prior_std: float,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    current = initial.astype(float, copy=True)
    current_log = log_posterior(current, deltas, prior_mean, prior_std)
    total_iterations = burn_in + samples * thin
    dim = int(initial.size)
    kept = np.empty((samples, dim), dtype=float)
    kept_index = 0
    accepted = 0

    for iteration in range(total_iterations):
        candidate = current + rng.normal(0.0, sigma, size=dim)
        candidate_log = log_posterior(candidate, deltas, prior_mean, prior_std)
        if math.log(max(float(rng.random()), 1e-15)) < min(0.0, candidate_log - current_log):
            current = candidate
            current_log = candidate_log
            accepted += 1

        if iteration >= burn_in and (iteration - burn_in) % thin == 0:
            kept[kept_index] = softmax(current)
            kept_index += 1

    assert kept_index == samples
    return kept, accepted / total_iterations


def rhat(chains: np.ndarray) -> np.ndarray:
    """Classic Gelman-Rubin R-hat for array [chains, draws, parameters]."""
    m, n, _ = chains.shape
    chain_means = chains.mean(axis=1)
    within = chains.var(axis=1, ddof=1).mean(axis=0)
    between = n * chain_means.var(axis=0, ddof=1)
    var_hat = ((n - 1) / n) * within + between / n
    return np.sqrt(var_hat / within)


def autocorrelation(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 2 or np.allclose(x, 0.0):
        return np.ones(n)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(x, size)
    acov = np.fft.irfft(f * np.conjugate(f), size)[:n]
    acov /= np.arange(n, 0, -1)
    return acov / acov[0]


def ess_one_parameter(chains: np.ndarray) -> float:
    """Conservative initial-positive-sequence ESS across chains."""
    m, n = chains.shape
    rho = np.mean([autocorrelation(chains[i]) for i in range(m)], axis=0)
    pair_sum_total = 0.0
    for k in range(1, n - 1, 2):
        pair_sum = float(rho[k] + rho[k + 1])
        if pair_sum <= 0.0:
            break
        pair_sum_total += pair_sum
    tau = max(1.0, 1.0 + 2.0 * pair_sum_total)
    return (m * n) / tau


def find_session_states(root: Path) -> list[Path]:
    states = sorted(root.glob("passengers/*/sessions/*/session_state.json"))
    if not states:
        # Allow passing the experiments parent rather than the formal root.
        states = sorted(root.glob("*/passengers/*/sessions/*/session_state.json"))
    if not states:
        raise FileNotFoundError(
            f"No passengers/*/sessions/*/session_state.json found under {root}"
        )
    return states


def parse_sigmas(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not values or any(x <= 0.0 for x in values):
        raise ValueError("All proposal sigmas must be positive")
    return values


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-root", type=Path, required=True,
                    help="Formal experiment root containing passengers/")
    ap.add_argument("--sigmas", default="0.2,0.3,0.4,0.5,2.0")
    ap.add_argument(
        "--feature-set", choices=("auto", "vam", "va", "vm"), default="auto",
        help=("Learnable feature subset for the offline posterior. For current "
              "3-feature fixed-TTC sessions, va projects to speed+acceleration and "
              "vm projects to speed+sickness. auto preserves the saved dimensions."),
    )
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--burn-in", type=int, default=1000)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--thin", type=int, default=2)
    ap.add_argument("--prior-mean", type=float, default=0.0)
    ap.add_argument("--prior-std", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20260729,
                    help="Base seed; default matches simulator replay_seed")
    ap.add_argument("--output-dir", type=Path,
                    default=Path("analysis/mcmc_proposal_sensitivity"))
    args = ap.parse_args()

    if args.chains < 2 or args.samples <= 0 or args.burn_in < 0 or args.thin <= 0:
        raise ValueError("Invalid MCMC chain/burn-in/sample/thin settings")
    if args.prior_std <= 0.0:
        raise ValueError("prior-std must be positive")

    sigmas = parse_sigmas(args.sigmas)
    states = find_session_states(args.experiment_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | str]] = []

    for state_path in states:
        state = json.loads(state_path.read_text())
        session = str(state.get("session_name") or state_path.parent.name)
        passenger = str(state.get("passenger_name") or state_path.parents[2].name)
        comparisons = state.get("posterior_comparisons", [])
        deltas = np.asarray(
            [row["delta_reward_features"] for row in comparisons], dtype=float
        )
        if deltas.ndim != 2 or deltas.shape[1] not in (2, 3, 4, 5) or len(deltas) == 0:
            raise ValueError(f"Invalid/empty posterior comparisons in {state_path}")
        saved_dim = int(deltas.shape[1])
        schema_version = int(state.get("schema_version", 0))
        saved_names = tuple(state.get("learnable_weight_names", []))
        feature_set = args.feature_set
        selected_indices = tuple(range(saved_dim))
        if feature_set != "auto":
            target_indices, target_names = FEATURE_SETS_3[feature_set]
            if saved_dim == 3:
                selected_indices = target_indices
                weight_names = target_names
                deltas = deltas[:, selected_indices]
            elif saved_dim == len(target_names) and saved_names == target_names:
                weight_names = target_names
            else:
                raise ValueError(
                    f"--feature-set {feature_set} does not match {state_path}: "
                    f"saved dimensions={saved_dim}, saved names={saved_names}"
                )
        elif saved_dim == 5:
            weight_names = WEIGHT_NAMES_5
        elif saved_names and len(saved_names) == saved_dim:
            weight_names = saved_names
        elif saved_dim == 3:
            weight_names = WEIGHT_NAMES_3_FIXED_TTC
        elif saved_dim == 2:
            weight_names = tuple(f"weight_{i}" for i in range(saved_dim))
        elif schema_version >= 6:
            weight_names = WEIGHT_NAMES_4_CURRENT
        else:
            weight_names = WEIGHT_NAMES_4_LEGACY
        dim = int(deltas.shape[1])

        fallback_latent = [0.0] * saved_dim
        saved_latent_full = np.asarray(
            state.get("last_latent_sample", fallback_latent), dtype=float
        )
        if saved_latent_full.shape != (saved_dim,):
            raise ValueError(f"Invalid last_latent_sample in {state_path}")
        saved_latent = saved_latent_full[list(selected_indices)]

        for sigma in sigmas:
            chain_draws = []
            acceptance = []
            for chain in range(args.chains):
                seed = stable_seed(args.seed, session, sigma, chain)
                if chain == 0:
                    initial = saved_latent.copy()
                else:
                    init_rng = np.random.default_rng(seed ^ 0x5A17C9E3)
                    initial = init_rng.normal(args.prior_mean, args.prior_std, size=dim)

                draws, acc = run_chain(
                    deltas, sigma, initial, seed,
                    burn_in=args.burn_in,
                    samples=args.samples,
                    thin=args.thin,
                    prior_mean=args.prior_mean,
                    prior_std=args.prior_std,
                )
                chain_draws.append(draws)
                acceptance.append(acc)

            all_chains = np.stack(chain_draws, axis=0)
            rh = rhat(all_chains)
            ess = np.asarray([
                ess_one_parameter(all_chains[:, :, j]) for j in range(dim)
            ])
            mean_w = all_chains.mean(axis=(0, 1))

            row: dict[str, float | str] = {
                "passenger": passenger,
                "session": session,
                "feature_set": feature_set if feature_set != "auto" else "saved",
                "sigma": sigma,
                "acceptance_mean": float(np.mean(acceptance)),
                "acceptance_min_chain": float(np.min(acceptance)),
                "acceptance_max_chain": float(np.max(acceptance)),
                "rhat_max": float(np.max(rh)),
                "ess_min": float(np.min(ess)),
            }
            for name, value in zip(weight_names, mean_w):
                row[f"weight_{name}"] = float(value)
            rows.append(row)
            print(
                f"{session:12s} sigma={sigma:g}  "
                f"acc={row['acceptance_mean']:.3f}  "
                f"Rhat(max)={row['rhat_max']:.4f}  "
                f"ESS(min)={row['ess_min']:.0f}"
            )

    detail_path = args.output_dir / "mcmc_proposal_sensitivity_by_session.csv"
    detail_fields = list(rows[0].keys())
    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for sigma in sigmas:
        selected = [r for r in rows if float(r["sigma"]) == sigma]
        acc = np.asarray([float(r["acceptance_mean"]) for r in selected])
        rh = np.asarray([float(r["rhat_max"]) for r in selected])
        ess = np.asarray([float(r["ess_min"]) for r in selected])
        summary_rows.append({
            "sigma": sigma,
            "acceptance_mean": float(acc.mean()),
            "acceptance_min_session": float(acc.min()),
            "acceptance_max_session": float(acc.max()),
            "rhat_median": float(np.median(rh)),
            "rhat_worst": float(rh.max()),
            "ess_median_min_parameter": float(np.median(ess)),
            "ess_worst_min_parameter": float(ess.min()),
        })

    summary_path = args.output_dir / "mcmc_proposal_sensitivity_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    metadata = {
        "experiment_root": str(args.experiment_root),
        "sigmas": sigmas,
        "feature_set": args.feature_set,
        "chains": args.chains,
        "burn_in": args.burn_in,
        "samples_per_chain": args.samples,
        "thin": args.thin,
        "prior_mean": args.prior_mean,
        "prior_std": args.prior_std,
        "base_seed": args.seed,
        "sessions": [str(p) for p in states],
        "note": (
            "Offline diagnostic uses the same posterior target and random-walk Metropolis "
            "proposal structure as the C++ learner, but NumPy RNG is not bit-for-bit the "
            "same as std::mt19937_64. Compare diagnostic distributions/metrics, not exact "
            "sample sequences, to an online C++ run."
        ),
    }
    (args.output_dir / "mcmc_proposal_sensitivity_metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )

    print("\nSummary across sessions")
    print("sigma  acc_mean  acc_range       Rhat_med  Rhat_worst  ESS_med  ESS_worst")
    for r in summary_rows:
        print(
            f"{r['sigma']:>4g}   {r['acceptance_mean']:.3f}    "
            f"[{r['acceptance_min_session']:.3f},{r['acceptance_max_session']:.3f}]   "
            f"{r['rhat_median']:.4f}     {r['rhat_worst']:.4f}       "
            f"{r['ess_median_min_parameter']:.0f}      {r['ess_worst_min_parameter']:.0f}"
        )

    print(f"\nWrote:\n  {detail_path}\n  {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
