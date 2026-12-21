"""Recompute the paper tables from archived episodes or a complete fresh run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run import PROFILES, ROOT, SCENARIOS

DATA = ROOT / "data"
ORDER = list(SCENARIOS)
METHODS = {"va": [0, 2], "vm": [0, 1], "vam": [0, 1, 2]}
FEATURES = ["speed", "sickness", "acceleration"]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def pairs_check(base, method, learning):
    pairs = read(base / "pairs.csv")
    require(len(pairs) == 2304 and pairs.groupby(["session", "update"]).size().eq(8).all(),
            f"{method} pair count")
    lookup = {(r.session, r.seed): r for r in learning.itertuples()}
    for row in pairs.itertuples():
        a, b = (lookup[row.session, s] for s in (row.left_seed, row.right_seed))
        require(max(a.weight_version, b.weight_version) == row.update - 1, "pair chronology")
        if b.mean_emotion > a.mean_emotion:
            a, b = b, a
        require(a.seed == row.preferred_seed and a.mean_emotion > b.mean_emotion, "pair label")
        delta = [getattr(a, f"reward_feature_{i}") - getattr(b, f"reward_feature_{i}")
                 for i in METHODS[method]]
        require(np.allclose(delta, json.loads(row.delta_reward_features), rtol=0, atol=1e-11),
                f"{method} {row.session} delta")


def load_method(root, method, archived):
    base = root / method if archived else root / method / "analysis"
    w = read(base / "weights_by_update.csv")
    l = read(base / ("learning.csv" if archived else "learning_trajectories.csv"))
    e = read(base / ("evaluation.csv" if archived else "evaluation_runs.csv"))
    require(set(w.method) == {method}, "method")
    for frame, n in ((w, 297), (l, 2304), (e, 1188)):
        require(len(frame) == n and set(frame.session) == set(ORDER), "incomplete experiment")
    for session, (_, k1, t1) in SCENARIOS.items():
        ws = w[w.session == session].sort_values("update")
        ls = l[l.session == session].sort_values("seed")
        es = e[e.session == session].sort_values(["weight_version", "seed"])
        require(ws["update"].tolist() == list(range(33)), "update index")
        require(ws.trajectory_count.eq(8 * ws["update"]).all(), "update interval")
        require(ls.seed.tolist() == list(range(20250722, 20250978)), "learning seeds")
        require(ls.weight_version.tolist() == np.repeat(range(32), 8).tolist(), "learning version")
        require(ls.k1.eq(k1).all() and ls.t1_s.eq(t1).all(), "Table I")
        require(es.seed.tolist() == list(range(30300000, 30300004)) * 33 and
                es.weight_version.tolist() == np.repeat(range(33), 4).tolist(), "evaluation seeds")
        require(ws.w_ttc.eq(0.5).all(), "fixed TTC")
        coeff = ws[["w_" + f for f in FEATURES]].to_numpy()
        require(np.allclose(coeff.sum(axis=1), 0.5), "preference mass")
        for i, name in enumerate(FEATURES):
            if i in METHODS[method]:
                require(np.allclose(2 * coeff[:, i], ws["pref_w_" + name]), "normalization")
            else:
                require((coeff[:, i] == 0).all(), "ablation")
    if archived:
        pairs_check(base, method, l)
        require(l.collision.sum() == e.collision.sum() == int(method == "vm"), "collision counts")
        if method == "vm":
            require(e.loc[e.collision, "weight_version"].tolist() == [20], "intermediate collision")
    print(method, "collisions (learning, all evaluation, final evaluation)",
          l.collision.sum(), e.collision.sum(), e[e.weight_version == 32].collision.sum())
    return w, e


def safety():
    d = read(DATA / "vam/safety.csv")
    require(len(d) == 3492 and not d.duplicated(["session", "evaluation", "version", "seed"]).any(),
            "safety rows")
    by_type = d.groupby("evaluation", sort=True)
    require(by_type.best_effort_frames.sum().tolist() == [34, 15], "best effort")
    require(by_type.nominal_motion_limit_exceedance_frames.sum().tolist() == [86, 20], "limits")
    require(d.motion_limit_exceedance_override_frames.sum() == 16 and
            d.motion_limit_exceedance_fallback_frames.sum() == 90, "limit breakdown")
    require(round(d.max_abs_lateral_acceleration_mps2.max(), 3) == 11.706, "peak acceleration")
    require(round(d[~d.evaluation].override_frames.mean() / 240 * 100, 3) == 1.621, "override")
    zh = d[d.evaluation & (d.version == 32) & (d.session == "zoey_high")]
    require(zh.threshold_frames.sum() * 0.25 == 7.75, "Zoey-high duration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, help="Output of a complete run.py all")
    parser.add_argument("--out", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()
    archived = args.fresh is None
    data = {m: load_method(args.fresh or DATA, m, archived) for m in METHODS}
    args.out.mkdir(parents=True, exist_ok=True)
    final = {m: e[e.weight_version == 32] for m, (_, e) in data.items()}
    means = {m: x.groupby("session").mean(numeric_only=True).loc[ORDER] for m, x in final.items()}
    scores = pd.DataFrame({m: x.mean_emotion for m, x in means.items()})
    w, e = data["vam"]
    initial = e[e.weight_version == 0].groupby("session").mean(numeric_only=True).loc[ORDER]
    last = means["vam"]
    table1 = pd.DataFrame.from_dict(PROFILES, orient="index", columns=["K1", "T1"])
    table2 = w[w["update"] == 32].set_index("session").loc[ORDER, ["pref_w_" + f for f in FEATURES]]
    table2.columns = ["wv", "wM", "wa"]
    table3 = pd.DataFrame(index=ORDER)
    for col, name in zip(["mean_speed_mps", "mean_misc", "rms_acceleration_mps2", "mean_emotion"], "vMae"):
        table3[name + "0"], table3[name + "32"] = initial[col], last[col]
    table4 = last[["max_misc", "minimum_ttc_s", "safety_override_percentage"]]
    table5 = pd.DataFrame.from_dict({
        m: [means[m].rms_acceleration_mps2.mean(), scores.loc["zoey_mid", m],
            int((x.session.str.startswith("zoey_") & (x.max_misc >= 1)).sum()),
            int((scores[m] == scores.max(axis=1)).sum())]
        for m, x in final.items()}, orient="index", columns=["RMS", "Zoey-mid", "failures", "wins"])
    for i, table in enumerate([table1, table2, table3, table4, table5], 1):
        print(f"\nTable {i}\n{table.round({'v0': 2, 'v32': 2} if i == 3 else 3).round(3).to_string()}")
        table.to_csv(args.out / f"table_{i}.csv")
    improved = int((last.mean_emotion > initial.mean_emotion).sum())
    print("Scenarios with higher four-seed mean emotion", improved)
    if archived:
        safety()
        reference = pd.read_csv(DATA / "paper.csv", dtype=str, index_col="session")
        values = pd.concat([table2, table3, table4], axis=1)
        for key in reference.columns:
            places = 2 if key in ("v0", "v32") else 3
            for session in ORDER:
                value = f"{values.loc[session, key]:.{places}f}"
                require(value == reference.loc[session, key], f"{session} {key} {value}")
        np.testing.assert_array_equal(table5.round(3).to_numpy(),
                                      [[0.554, -167.517, 2, 4], [0.719, 0.762, 0, 4], [0.561, 0.756, 1, 1]])
        require(improved == 7, "mean emotion")
        changes = w[w["update"] >= 30].groupby("session").weight_l1_change.mean()
        require(changes.idxmax() == "bob_high" and round(changes.max(), 3) == 0.030, "late change")
        print("Archived checks passed.")


if __name__ == "__main__":
    main()
