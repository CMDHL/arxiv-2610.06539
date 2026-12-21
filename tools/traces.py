"""Check equations against five historical learning logs or a new run."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(path, session, row):
    trace = pd.read_csv(path)
    frames = trace.iloc[1:]
    v = frames.ego_speed_mps.to_numpy()
    m = frames.passenger_0_misc.to_numpy()
    prior = trace.passenger_0_misc.to_numpy()[:-1]
    ax = frames.accel_mps2.to_numpy()
    ay = frames.lateral_accel_mps2.to_numpy()
    profile = session.split("_")[0]
    if profile == "alice":
        emotion = np.abs(v)
        vision = np.full(len(m), "internal")
    else:
        bob = profile == "bob"
        vision = np.where(prior < (0.8 if bob else 1), "internal",
                          np.where(prior < 2, "external", "closed"))
        if bob:
            emotion = np.abs(v) - 2 * np.abs(ax) - 3 * np.abs(ay) - 4 * m
        else:
            emotion = np.where(m < 1, np.clip(np.abs(v) / 25, 0, 1),
                               -1000 * np.clip(m, 1, 10))
    np.testing.assert_array_equal(vision, frames.passenger_0_vision_mode)
    np.testing.assert_allclose(emotion, frames.passenger_0_emotion, rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(emotion.mean(), row.mean_emotion, rtol=2e-7, atol=2e-7)
    z = np.clip((m - 0.75) / 0.25, 0, 1)
    sickness = 0.75 * (6*z**5 - 15*z**4 + 10*z**3) + 0.025 * np.clip(m, 0, 10)
    accel = 0.5 * ((ax / np.where(ax >= 0, 2.2, 4))**2 + (ay / 2.2)**2)
    reward = -np.array([np.sum(((25 - v) / 25)**2), sickness.sum(), accel.sum()])
    if len(v) * 0.25 != row.total_time_s or bool(frames.collision.any()) != row.collision:
        raise ValueError(path)
    if row.collision:
        reward *= 60 / row.total_time_s
    ref = [getattr(row, f"reward_feature_{i}") for i in range(3)]
    np.testing.assert_allclose(reward, ref, rtol=2e-7, atol=2e-7, err_msg=str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, help="Output directory of run.py")
    args = parser.parse_args()
    n = 0
    if args.fresh:
        for table in args.fresh.glob("*/analysis/learning_trajectories.csv"):
            for row in pd.read_csv(table).itertuples():
                run = table.parents[1] / "passengers" / row.passenger / "sessions" / row.session / row.trajectory_id
                check(run / "simulation_log.csv", row.session, row)
                n += 1
    else:
        for path in (ROOT / "data/traces").glob("*.csv"):
            method, name, level, seed = path.stem.split("_")
            session = f"{name}_{level}"
            data = pd.read_csv(ROOT / "data" / method / "learning.csv")
            row, = data[(data.session == session) & (data.seed == int(seed))].itertuples()
            check(path, session, row)
            n += 1
    if n == 0 or (not args.fresh and n != 5):
        raise ValueError("Missing traces")
    print(f"Checked vision, emotion, duration, collision and rewards on {n} learning episodes.")


if __name__ == "__main__":
    main()
