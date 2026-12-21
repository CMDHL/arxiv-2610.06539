# Preference-Adaptive Control in Autonomous Driving

Companion code for [arXiv:2610.06539](https://arxiv.org/abs/2610.06539) (Zhongyu Mo, Shanting Wang, Huaijin Hu and Andreas A. Malikopoulos). This cleaned-up release includes the simulator and analysis scripts needed to rerun the experiments from scratch. All traffic and passengers are simulated. No external dataset is required.

## Setup

Use Python 3.11 or 3.12, a C++20 compiler, CMake 3.20+, Boost 1.75+ with Boost.JSON and NLopt 2.11.0.

- **macOS** — Install the Xcode Command Line Tools and run `brew install cmake boost nlopt`. Homebrew may supply newer versions.
- **Linux** — Install Clang, libc++, libc++abi and the development packages for Boost and NLopt. Run `export CXX=clang++` and `export CXXFLAGS="-stdlib=libc++"` before building.

From the repository root, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce the experiments

The first command builds the simulator and runs all 10,476 learning and evaluation episodes for VAM, VA and VM. Use a new output directory and allow several GB for logs. The remaining commands analyze the new run.

```sh
python tools/run.py all --out experiments/full
python tools/tables.py --fresh experiments/full --out results/full/tables
python tools/safety.py experiments/full/vam
python tools/diagnostics.py --fresh experiments/full/vam --out results/full/diagnostics
```

- **Tables I–V and MCMC diagnostics** are in `results/full/tables/` and `results/full/diagnostics/`.
- **Trajectories, learned weights and safety statistics** are under `experiments/full/`. See `vam/analysis/safety.csv` for VAM safety metrics.

Keep `--fresh` on the table and diagnostic commands. Omitting it selects the archived data.

## Reproducibility

On the original Intel Mac, a clean rebuild matched all 33 tested episodes, including both VM collisions. On Linux, the same seeds produced different trajectories. For VM Alice-high (seed `20250722`), the original run ended in a collision at 15.5 s. The Linux run completed 60 s without a collision. The full set of 10,476 episodes has not been rerun.

[Experiment logic and source files](VERIFICATION.md#experiment-logic) · [Tested environments and verification results](VERIFICATION.md)

[MIT License](LICENSE) · Third-party dependencies retain their own licenses.
