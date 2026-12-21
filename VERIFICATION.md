# Verification record

Target manuscript [arXiv:2610.06539v1](https://arxiv.org/pdf/2610.06539v1), 5 October 2026. All data in this release are simulated. The source revision IDs below identify snapshots from a private development history. Everything needed for the checks in the README is included here.

## Source selection

The C++ files and `config.json` are byte-identical to revision `9aa61948e8e45a64c0616e71b672cbdc59b7f30c`. CMake adds a replay target, enables smoke-test assertions in Release builds and isolates the temporary test directory. The two historical Python scripts are `analyze_experiment.py` and `mcmc_proposal_sensitivity.py`. Their Git blob IDs are `b9800454fa9923520b13a4d07fb5e4a57a5f7575` and `e22c7b603ddd6168b0e8b4e080d6666ed1d1ce1d`, respectively. Both are present at `d478ad96cf1b72b2bde5179ecc4cb220bf5219a9`. The remaining tools are new reproduction utilities.

The tracked Intel macOS executable has SHA-256 `3a3182c6f600ef537c2bc6f615af8f2fd840078a72ed2691174b42077eea76fc` at the candidate revision, the VAM data revision `7e7389cd8`, the ablation revision `2ff7009c5` and the September 23 snapshot `d478ad96c`. The tracked core, session and CLI object files and static library also have identical Git blob IDs at the first three revisions. The executable and build products are excluded from this repository.

The later source snapshot freezes vision within the prediction horizon and excludes collisions from learning. The selected simulator evaluates the passenger policy on each predicted state (Assumption 6), and scales the accumulated features of a collision-terminated episode by nominal over observed duration (§III-B). The logged VM Alice-high learning episode with seed 20250722 ended at 15.5 s, was marked eligible, and appeared in the first comparison batch against seed 20250726. The trace check recovers its three stored reward features using the 60/15.5 multiplier.

An executable stored alongside a dataset cannot establish which file a process launched. No per-run binary digest was available in the inspected launch records. Evidence for the collision policy is strongest for VM. VA and VAM had no learning collisions. The historical VAM directory name contains “fixedvision”, but its name alone cannot establish the prediction policy. The logged vision checks concern realized passenger states. The separate October rerun is outside these datasets.

## Data and checks

| Method | Historical experiment directory | Learning | Evaluation | Comparisons |
|---|---|---:|---:|---:|
| VAM | vam_fixedvision_60s_256_20260918_191151 | 2,304 | 1,188 | 2,304 |
| VA | ablation_va_60s_256_20260921_044235 | 2,304 | 1,188 | 2,304 |
| VM | ablation_vm_60s_256_20260921_044235 | 2,304 | 1,188 | 2,304 |

The four input CSVs per method (learning, evaluation, weights and pairs) matched the historical Git files by content. The compact extracts retain the original numeric strings. Pair IDs were replaced with session-local learning seeds. All ordered feature differences matched the posterior comparison buffers in the 27 session states. All VAM episode keys and seven reported metrics were cross-checked against the historical frame-derived `run_metrics.csv` at revision `7ad7b80b9` with relative and absolute tolerances of 2e-7.

| File under data | Contents |
|---|---|
| METHOD/learning.csv | Learning seed, weight version at launch, susceptibility, duration, collision, emotion and cumulative reward features in speed, MISC, acceleration order |
| METHOD/evaluation.csv | Per-episode metrics at every weight version, including version 0 and version 32 |
| METHOD/pairs.csv | Ordered selected pairs with preferred-minus-rejected differences in active feature order |
| METHOD/weights_by_update.csv | Original update log. The pref_w columns sum to one. The corresponding MPC coefficients sum to 0.5 |
| vam/latent.json | Final stored latent values used to initialize the first post-hoc chain |
| vam/safety.csv | Per-episode counts from the archived frame audit. Motion checks cover speed above 25 m/s, absolute lateral acceleration above 2.2 m/s² or absolute yaw above 0.55 rad, with tolerance 1e-6 |
| traces/ | Five original simulation logs named by method, session and learning seed |
| paper.csv | Transcribed rounded Tables II–IV, used only as test expectations |

Table I comes from the protocol and is checked against every learning row. Tables II–V are computed before checking the printed reference values. VAM had 34 learning and 15 evaluation best-effort steps, and 86 learning and 20 evaluation motion-limit exceedances. Of those 106 exceedances, 90 occurred in fallback and 16 during supervisor intervention. Peak absolute lateral acceleration was 11.706 m/s². The full historical frame archive is excluded, so the safety totals are recomputed from episode counts.

VM had one learning collision and one intermediate evaluation collision (Alice-high, version 20, seed 30300000, 16.75 s). None of the 108 final-weight evaluations across all three methods collided. VAM and VA had no collisions at any version.

## Numerical reproduction

The verification environment was x86-64 Linux, Clang 19.1.7 with libc++ 19, Boost 1.83, NLopt 2.11.0, Release mode and Python 3.12. The historical build cache reports Intel macOS, Apple tooling and Boost 1.90. The inspected historical run configurations report NLopt 2.11.0.

- The assertion-enabled C++ smoke test passed. Replaying 864 updates from saved pairs matched the effective coefficients and mean acceptance rates to a maximum absolute error of 1.11e-16. This tests sampling conditional on the selected comparisons. It does not regenerate the closed-loop episodes or the pair ranking.
- Online learning used 1,000 burn-in iterations and 2,000 retained draws per chain with thinning 2. The separate NumPy diagnostic used 2,000 burn-in iterations and 4,000 retained draws per chain with thinning 2. Both use four chains and proposal standard deviation 0.3. The longer diagnostic recovers the archived per-session results, including worst R-hat 1.004795 (Alice-low) and minimum ESS 491.832492 (Zoey-medium). Using the online lengths for this diagnostic gives 1.0102 and 292 instead.
- A fresh trial ran eight learning and eight evaluation episodes for Alice-high per method, 48 episodes total. The five historical and 24 fresh learning traces checked by the trace utility passed. The complete 10,476-episode grid was not rerun.

For seed 20250722, the three methods had matching original and rebuilt run settings apart from output location. Closed-loop results still diverged. The table shows mean speed in m/s for the first Alice-high learning episode.

| Method | Archived | Linux rebuild |
|---|---:|---:|
| VAM | 19.410 | 18.638 |
| VA | 19.417 | 19.059 |
| VM | 16.078 | 15.916 |

The Linux VM episode completed 60 s without the historical collision. The cross-platform cause has not been isolated. Standard-library random draws and numerical solver trajectories are potential sources of variation. Use the archived inputs to verify published numbers and report new simulations with their own build and run provenance.
