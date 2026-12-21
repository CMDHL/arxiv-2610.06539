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

## Intel Mac closed-loop check

On 21 December 2026, both the historical executable and a clean Release build of `d0604e8` matched **33/33** archived cases on the original Intel Mac. Each comparison covered 7,602 rows of `simulation_log.csv`, including the initial states. Only `mpc_solve_time_s` was excluded. No other logged field differed at any time. The NPC metadata, NPC motion logs and predicted MPC trajectories also matched byte for byte. The simulation CSV stores up to ten significant digits, and the two geometry CSVs store up to seven. These comparisons cannot detect differences below the recorded precision.

| Alice-high learning seed 20250722 | Archived mean speed (m/s) | Historical executable | Release rebuild | Outcome on all three |
|---|---:|---:|---:|---|
| VAM | 19.410003818 | 19.410003818 | 19.410003818 | 60 s, completed |
| VA | 19.417165324 | 19.417165324 | 19.417165324 | 60 s, completed |
| VM | 16.077736176 | 16.077736176 | 16.077736176 | 15.5 s, collision with NPC 13 |

At 15.25 s the VM trace shows 0.01641467453 m clearance and no feasible supervisor candidate. At 15.5 s clearance reaches zero. Both runs kept the episode eligible and selected its comparison with seed 20250726, which was preferred. The other archived collision also recurred at 16.75 s with NPC 2 in the isolated VM version 20 case.

### Sampling and references

- Per executable, 30 episodes ran in three fresh Alice-high sessions. Each method used learning seeds 20250722–20250729, four workers, an update after episode eight and one evaluation at seed 30300000 before and after the update. The first 24 ordered pairs, their labels and feature differences, all three sets of updated weights and the acceptance rates matched exactly.
- Three single episodes used the archived update coefficients from `weights_by_update.csv`. VAM used Bob-high seed 20250872 at version 18 and Zoey-high seed 20250777 at version 6. VM used Alice-high seed 30300000 at version 20. The CLI ran each as a new one-episode session with learning disabled in a temporary configuration. The CLI normalizes the supplied coefficients once, as the original session does when launching a trajectory after an update. The versions identify the historical inputs. These tests did not regenerate the preceding updates or the evaluation schedule.
- The reference files came directly from the three historical experiment directories at `d478ad96c`, indexed by method, session, seed and launch version. All five bundled simulation logs matched those source files byte for byte. All 33 durations, collision outcomes and mean emotions, the three reward features for each of the 26 learning cases and the remaining metrics in the seven evaluation records matched the compact CSVs. Maximum absolute numeric error was zero for each executable.
- [data/closed_loop.csv](data/closed_loop.csv) contains SHA-256 fingerprints computed from the historical files. [tools/closed_loop.py](tools/closed_loop.py) hashes the ordered simulation rows as compact JSON with string values, the NPC metadata plus a newline and the initial NPC row, and the raw NPC and MPC CSVs. A fingerprint difference can also reflect formatting. For cases without bundled logs the hashes identify the affected file only.

### Build and independent checks

The test machine used an Intel Core i7-1068NG7, macOS 26.5.2, SDK 26.5, CMake 3.27.0, Apple Clang 21.0.0.21000101, libc++, Boost 1.90.0 and NLopt 2.11.0. The simulator target used C++20, `-O3 -DNDEBUG`. The historical build cache recorded the same compiler version, SDK and Release profile. Both executables linked to the same installed NLopt library. The original and release Git trees for `cpp/` and the blobs for `config.json` matched.

| Artifact | SHA-256 |
|---|---|
| Historical executable | `3a3182c6f600ef537c2bc6f615af8f2fd840078a72ed2691174b42077eea76fc` |
| Ordinary rebuild used for the comparisons | `6bd3544ddae7dc3efa2bc2ee9dbc8af43219fc458d21d8ca275f02e9d66d2398` |
| Configuration | `210947fbe40cdb476e18001235b3b77d7d577a22cc57b5e1280a75054b56971d` |
| Loaded NLopt library on the test machine | `48df84f290424f7c4873563d9c22a8bac88021a768f9de7b8c6a39b6ae0e15f2` |

Only the core, session and recording objects differed among the ten objects linked into the executable. Each contained an absolute source path. A separate diagnostic build added only `-ffile-prefix-map=<release-root>=<historical-source-root>`, using the original source prefix from the cache. Its executable matched the historical binary byte for byte. No simulator source changed. The ordinary binary digest depends on checkout location.

The archived table checks, all five trace checks and the VAM diagnostics passed with Python 3.11.9, NumPy 2.3.5 and pandas 2.2.3. Worst R-hat was 1.004795 and minimum ESS was 491.832492. The C++ replay matched 864/864 updates with zero maximum absolute error across the three coefficients and acceptance rate. That comparison used Python 3.11.9 and NumPy 2.4.3.

### Sensitivity to the launch weights

Two additional controls on the rebuilt executable used the same seed and compared the initial `--stream-json` configurations. Apart from the output directory, only the indicated weight values differed. A ULP here is one step between adjacent representable doubles.

| VAM control | Input difference | First difference in simulation CSV | Mean speed, reference → control (m/s) |
|---|---|---|---:|
| Bob-high 20250872 | Acceleration weight +1 ULP | 1.75 s, lateral position 0.01025262218 → 0.01025262215 m | 19.170708 → 20.240574 |
| Zoey-high 20250777 | Speed, sickness and acceleration weights each +1 ULP | 0.50 s, lateral position −0.001708663906 → −0.001708663905 m | 19.317572 → 15.426832 |

For Bob, copying the final `run_config.json` weights into the temporary configuration introduced the difference. The launch acceleration coefficient was `0.20822483371843278`. The recorder reads and rewrites the configuration when saving after-weights in [recording.cpp](cpp/src/recording.cpp). An isolated Boost.JSON 1.90 serialize/parse test using the default parser reproduced the change to `0.2082248337184328`. Even the matching run's final JSON contains this latter value. For Zoey, passing already normalized coefficients through CLI normalization again changed all three values. Launching a fresh learning session from the update row also reproduced that perturbed trajectory. The first NPC motion differences in the two controls occurred at 2.00 and 0.75 s respectively. Initial traffic matched.

These tests demonstrate sensitivity to last-bit input differences. They do not establish the cause of the earlier Linux result. The Linux per-frame outputs were unavailable for this comparison. Use the README's `--first` check on that build to identify the first differing logged field and compare initial traffic before attributing the change to random draws or optimization. The 33 cases cover a small subset of the 10,476 episodes. No per-run executable digest was recovered for the original experiments.
