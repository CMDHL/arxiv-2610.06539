# Preference-Adaptive Control in Autonomous Driving

Companion code and compact simulation records for [Zhongyu Mo, Shanting Wang, Huaijin Hu and Andreas A. Malikopoulos, arXiv:2610.06539v1](https://arxiv.org/abs/2610.06539v1).

**Start with the archived results.** Tables I–V and the post-hoc MCMC diagnostics reproduce at the precision printed in the paper. The C++ sampler reproduces all 864 updates from the saved comparisons with libc++. On the original Intel Mac, both the historical executable and a clean rebuild matched 33 archived closed-loop cases, including both VM collisions. The Linux rebuild missed the learning collision. See [verification and limitations](VERIFICATION.md).

## Recompute the paper results

From the repository root, using Python 3.12 on macOS or Linux, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python tools/tables.py
python tools/diagnostics.py
python tools/traces.py
```

These commands need no simulator build or external dataset. Tables and diagnostics are written under `results/`. The table checks include episode counts, seeds, feature differences, pair labels, the fixed TTC weight, safety counts and rounded results. The trace check uses five original learning episodes, including a collision.

| Method | Learned features | Final RMS acceleration (m/s²) | Zoey-medium mean emotion | Zoey episodes with MISC ≥ 1 | Highest scenario mean emotion |
|---|---|---:|---:|---:|---:|
| VA | Speed, acceleration | 0.554 | −167.517 | 2/12 | 4/9 |
| VM | Speed, MISC | 0.719 | 0.762 | 0/12 | 4/9 |
| VAM (full) | Speed, MISC, acceleration | 0.561 | 0.756 | 1/12 | 1/9 |

For VAM, mean emotion increased in 7 of 9 scenarios between the initial and final weights. Table V compares the three methods at their final weights. These are different comparisons.

## Build and replay the learning updates

Use CMake 3.20 or newer, a C++20 compiler, Boost headers with Boost.JSON (≥1.75) and NLopt 2.11.0. The original build used Apple Clang on Intel macOS. On macOS the dependencies can be installed with `brew install cmake boost nlopt`. Check the installed NLopt version before comparing results.

For Linux, install the Clang, libc++, libc++abi, Boost and NLopt development packages. Use a new build directory when changing compilers. The verified Linux build used Clang 19 and libc++ 19. On macOS, omit the first two exports to use the default Apple toolchain.

```sh
export CXX=clang++
export CXXFLAGS="-stdlib=libc++"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
ctest --test-dir build --output-on-failure
python tools/replay.py --jobs 4
```

The replay starts with uniform preferences and passes each cumulative set of feature differences into the original C++ posterior sampler. It checks all three effective preference coefficients and chain-averaged acceptance for every update. Expected with the tested toolchain is 864/864 within an absolute tolerance of 1e-10. A different standard library can change normal draws even with the same seed.

## Compare short closed-loop runs

After building, use a new output directory for each command. These checks need only the Python standard library and the simulator.

```sh
python3 tools/closed_loop.py --first --out experiments/first
python3 tools/closed_loop.py --out experiments/sample
```

The first command runs Alice-high seed 20250722 in all three methods. The second runs 33 cases, including the first online update per method and three isolated replays at archived weights. Use `--binary PATH` to test another trusted executable. To inspect an existing Alice-high trial from `tools/run.py` without rerunning it, use `python3 tools/closed_loop.py --first --check experiments/trial`.

The check exits nonzero on a mismatch. It compares recorded values exactly except solver wall time. For the five bundled traces it reports the first differing simulation field and time. The [Intel Mac results and sensitivity tests](VERIFICATION.md#intel-mac-closed-loop-check) explain how to interpret differences.

## Run new experiments

The runner performs a clean rebuild, runs the smoke test and requires a new output directory. Each run records its commands and SHA-256 hashes in `manifest.json`. Keep the manifest with your local results. Commands can contain absolute local paths.

For one update in each method, run

```sh
python tools/run.py all --session alice_high --runs 8 --out experiments/trial
python tools/traces.py --fresh experiments/trial
```

For the full protocol, allow space for 10,476 episodes and their per-step logs. The full set is computationally expensive. To run only one method, replace `all` with `vam`, `va` or `vm`. The following table command expects all three complete methods.

```sh
python tools/run.py all --out experiments/full
python tools/tables.py --fresh experiments/full --out results/fresh
python tools/diagnostics.py --fresh experiments/full/vam --out results/fresh-diagnostics
python tools/traces.py --fresh experiments/full
```

Each method runs Alice, Bob and Zoey at low, medium and high susceptibility. Each session uses 256 learning seeds starting at 20250722, 8 episodes per update and four evaluation seeds (30300000–30300003) at versions 0–32. Episodes last up to 60 s. The controller uses 0.25 s steps, a 40-step horizon, four command blocks and a fixed TTC coefficient of 0.5.

`tools/analyze_experiment.py` processes each new method directory automatically. Its learning CSV records post-episode weights in the weight columns. At an update boundary, use `weight_version` and `weights_by_update.csv` to recover the weights that controlled the episode. The original CLI help mentions an optional GUI visualizer that is outside this headless release.

This is simulation research with synthetic passengers. The supervisor can exhaust its candidate set, and motion limits were exceeded in the archived experiments.
