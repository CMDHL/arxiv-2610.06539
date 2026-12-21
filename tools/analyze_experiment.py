#!/usr/bin/env python3
"""Analyze a complete thesis MPC experiment root and generate reproducible tables/plots.

Usage (run from thesis_mpc_simulator root):
    python3 tools/analyze_experiment.py \
        --experiment-root experiments/<experiment_name> \
        --output-dir experiments/<experiment_name>/analysis

The script reads the saved JSON summaries and compact simulation_log.csv files. It
does not require mpc_trajectory_log.csv or npc_log.csv for the standard batch summary.
"""
from __future__ import annotations

import argparse
import json
import math
import csv
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import matplotlib.pyplot as plt

WEIGHT_KEYS = ["speed", "sickness", "acceleration", "ttc", "headway"]
METRIC_KEYS = [
    "mean_speed_mps",
    "mean_misc",
    "max_misc",
    "rms_acceleration_mps2",
    "minimum_ttc_s",
    "safety_override_percentage",
    "solver_fallback_percentage",
    "collision",
]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_float(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def normalized_preference_weights(weights: Dict[str, Any], active_names: Optional[Iterable[str]] = None) -> Dict[str, float]:
    names = tuple(active_names or ("speed", "sickness", "acceleration"))
    values = {k: safe_float(weights.get(k)) for k in names}
    if not values or not all(math.isfinite(v) and v >= 0.0 for v in values.values()):
        return {}
    total = sum(values.values())
    if total <= 0.0:
        return {}
    return {k: v / total for k, v in values.items()}


def session_dirs(root: Path) -> List[Path]:
    return sorted(p for p in root.glob("passengers/*/sessions/*") if p.is_dir())


def sensitivity_from_name(name: str) -> str:
    for suffix in ("low", "mid", "high"):
        if name.lower().endswith("_" + suffix):
            return suffix
    return "unknown"


def display_session_label(name: str) -> str:
    parts = name.split("_")
    if len(parts) >= 2:
        return f"{parts[0].capitalize()}-{parts[-1].capitalize()}"
    return name.replace("_", " ").title()


def direct_learning_run_dirs(session: Path) -> Iterable[Path]:
    for p in sorted(session.iterdir()):
        if not p.is_dir() or p.name == "evaluations":
            continue
        if (p / "preference_alignment.json").exists() or (p / "experiment_summary.json").exists():
            yield p


def parse_run(run_dir: Path, passenger: str, session_name: str, evaluation: bool = False,
              weight_version: Optional[int] = None) -> Optional[Dict[str, Any]]:
    pref_path = run_dir / "preference_alignment.json"
    summary_path = run_dir / "experiment_summary.json"
    cfg_path = run_dir / "run_config.json"
    pref = load_json(pref_path) if pref_path.exists() else {}
    summary = load_json(summary_path) if summary_path.exists() else {}
    cfg = load_json(cfg_path) if cfg_path.exists() else {}
    trajectory = pref.get("trajectory", {})
    metrics = summary.get("metrics", {})
    launch = cfg.get("launch", {})
    pconf = cfg.get("config", {}).get("passenger", {})
    mconf = cfg.get("config", {}).get("mpc", {})

    if not pref and not summary:
        return None

    # Always scan the compact 4 Hz simulation log. Besides filling fields that
    # evaluation JSON omits, this captures minimum body clearance and realized
    # TTC cost for every run without requiring the large MPC prediction logs.
    log_min_ttc = float("nan")
    log_min_distance = float("nan")
    log_collision = False
    override_reasons: Counter[str] = Counter()
    ttc_cost_values: List[float] = []
    emotion_values: List[float] = []
    sim_log = run_dir / "simulation_log.csv"
    if sim_log.exists():
        with sim_log.open("r", encoding="utf-8", newline="") as f:
            for rec in csv.DictReader(f):
                ttc = safe_float(rec.get("minimum_ttc_s"))
                if math.isfinite(ttc):
                    log_min_ttc = ttc if not math.isfinite(log_min_ttc) else min(log_min_ttc, ttc)
                dist = safe_float(rec.get("minimum_body_clearance_m", rec.get("minimum_npc_distance_m")))
                if math.isfinite(dist):
                    log_min_distance = dist if not math.isfinite(log_min_distance) else min(log_min_distance, dist)
                tc = safe_float(rec.get("mpc_ttc_cost"))
                if math.isfinite(tc):
                    ttc_cost_values.append(tc)
                # Match preference statistics: exclude the initial t=0 frame.
                time_s = safe_float(rec.get("time_s"))
                emotion = safe_float(rec.get("passenger_0_emotion"))
                if math.isfinite(emotion) and (not math.isfinite(time_s) or time_s > 0.0):
                    emotion_values.append(emotion)
                collision_value = str(rec.get("collision", "")).strip().lower()
                log_collision = log_collision or collision_value in {"1", "true", "yes"}
                override_value = str(rec.get("safety_override", "")).strip().lower()
                if override_value in {"1", "true", "yes"}:
                    reason = str(rec.get("safety_override_reason", "")).strip() or "unspecified"
                    override_reasons[reason] += 1

    out: Dict[str, Any] = {
        "passenger": passenger,
        "session": session_name,
        "sensitivity": sensitivity_from_name(session_name),
        "method": pref.get("preference_method", mconf.get("method")),
        "trajectory_id": trajectory.get("trajectory_id", run_dir.name),
        "evaluation_run": bool(evaluation or summary.get("evaluation_run", False)),
        "weight_version": weight_version if weight_version is not None else launch.get("weight_version"),
        "session_experiment_index": launch.get("session_experiment_index"),
        "seed": launch.get("traffic_seed"),
        "terminal_state": summary.get("terminal_state"),
        "terminal_reason": summary.get("terminal_reason"),
        "k1": pconf.get("k1", summary.get("passenger", {}).get("k1")),
        "t1_s": pconf.get("t1_s", summary.get("passenger", {}).get("t1_s")),
        "total_time_s": metrics.get("total_time_s", trajectory.get("end_time_s")),
        "mean_speed_mps": metrics.get("mean_speed_mps", trajectory.get("mean_speed_mps")),
        "mean_misc": metrics.get("mean_misc", trajectory.get("mean_misc")),
        "max_misc": metrics.get("max_misc", trajectory.get("max_misc")),
        "rms_acceleration_mps2": metrics.get("rms_acceleration_mps2", trajectory.get("rms_acceleration_mps2")),
        "minimum_ttc_s": trajectory.get("minimum_ttc_s", log_min_ttc),
        "minimum_body_clearance_m": log_min_distance,
        "mean_mpc_ttc_cost": (sum(ttc_cost_values) / len(ttc_cost_values)) if ttc_cost_values else float("nan"),
        "safety_override_percentage": metrics.get("safety_override_percentage", trajectory.get("safety_override_percentage")),
        "solver_fallback_percentage": metrics.get("solver_fallback_percentage", trajectory.get("solver_fallback_percentage")),
        "fallback_percentage": metrics.get("fallback_percentage"),
        "collision": trajectory.get("collision", log_collision or summary.get("terminal_state") == "collision"),
        "mean_emotion": trajectory.get("mean_emotion", (sum(emotion_values) / len(emotion_values)) if emotion_values else float("nan")),
        "min_emotion": trajectory.get("min_emotion", min(emotion_values) if emotion_values else float("nan")),
        "preference_applied": pref.get("applied", summary.get("preference_alignment_applied")),
        "preference_reason": pref.get("reason", summary.get("preference_update_reason")),
    }
    for reason, count in override_reasons.items():
        key = "override_reason_" + "".join(ch.lower() if ch.isalnum() else "_" for ch in reason).strip("_")
        out[key] = count
    reward_features = trajectory.get("reward_features", [])
    for i, value in enumerate(reward_features):
        out[f"reward_feature_{i}"] = value
    weights = pref.get("weights_after", summary.get("weights_after", {}))
    for k in WEIGHT_KEYS:
        if k in weights:
            out[f"w_{k}"] = weights[k]
    learned = pref.get("learnable_weights_after", {})
    if learned:
        for k in ("speed", "sickness", "acceleration"):
            if k in learned:
                out[f"pref_w_{k}"] = learned[k]
    if "fixed_ttc_weight" in pref:
        out["fixed_w_ttc"] = pref["fixed_ttc_weight"]
    return out


def collect_learning_runs(session: Path, passenger: str, session_name: str) -> List[Dict[str, Any]]:
    rows = []
    for d in direct_learning_run_dirs(session):
        row = parse_run(d, passenger, session_name)
        if row:
            rows.append(row)
    rows.sort(key=lambda r: (r.get("session_experiment_index") is None,
                             r.get("session_experiment_index") if r.get("session_experiment_index") is not None else 10**9,
                             r.get("trajectory_id", "")))
    return rows


def collect_evaluations(session: Path, passenger: str, session_name: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    eval_root = session / "evaluations"
    if not eval_root.exists():
        return rows
    for wdir in sorted(eval_root.glob("weights_*")):
        try:
            version = int(wdir.name.split("_")[-1])
        except ValueError:
            version = None
        for run_dir in sorted(p for p in wdir.iterdir() if p.is_dir()):
            row = parse_run(run_dir, passenger, session_name, evaluation=True, weight_version=version)
            if row:
                rows.append(row)
    return rows


def collect_updates(session: Path, passenger: str, session_name: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    updates: List[Dict[str, Any]] = []
    pairs: List[Dict[str, Any]] = []
    initial_added = False
    update_index = 0
    for d in direct_learning_run_dirs(session):
        p = d / "preference_alignment.json"
        if not p.exists():
            continue
        pref = load_json(p)
        if not initial_added:
            wb = pref.get("weights_before", {})
            if wb:
                row = {"passenger": passenger, "session": session_name,
                       "sensitivity": sensitivity_from_name(session_name),
                       "method": pref.get("preference_method"), "update": 0,
                       "trajectory_count": 0, "mcmc_acceptance_rate": float("nan")}
                for k in WEIGHT_KEYS:
                    if k in wb:
                        row[f"w_{k}"] = wb[k]
                learned_wb = pref.get("learnable_weights_before", {})
                for k in ("speed", "sickness", "acceleration"):
                    if k in learned_wb:
                        row[f"pref_w_{k}"] = learned_wb[k]
                if "fixed_ttc_weight" in pref:
                    row["fixed_w_ttc"] = pref["fixed_ttc_weight"]
                updates.append(row)
                initial_added = True
        if not pref.get("applied", False):
            continue
        update_index += 1
        wa = pref.get("weights_after", {})
        wb = pref.get("weights_before", {})
        mcmc = pref.get("mcmc", {})
        row = {"passenger": passenger, "session": session_name,
               "sensitivity": sensitivity_from_name(session_name),
               "method": pref.get("preference_method"), "update": update_index,
               "trajectory_count": pref.get("system_buffer_size"),
               "candidate_pair_count": pref.get("candidate_pair_count"),
               "sampled_pair_count": pref.get("sampled_pair_count"),
               "mcmc_acceptance_rate": mcmc.get("acceptance_rate"),
               "mcmc_retained_sample_count": mcmc.get("retained_sample_count")}
        for k in WEIGHT_KEYS:
            if k in wa:
                row[f"w_{k}"] = wa[k]
        learned_wa = pref.get("learnable_weights_after", {})
        learned_wb = pref.get("learnable_weights_before", {})
        l1 = 0.0
        if learned_wa:
            for k in ("speed", "sickness", "acceleration"):
                if k in learned_wa:
                    row[f"pref_w_{k}"] = learned_wa[k]
                    if k in learned_wb:
                        l1 += abs(float(learned_wa[k]) - float(learned_wb[k]))
        else:
            for k in WEIGHT_KEYS:
                if k in wa and k in wb:
                    l1 += abs(float(wa[k]) - float(wb[k]))
        if "fixed_ttc_weight" in pref:
            row["fixed_w_ttc"] = pref["fixed_ttc_weight"]
        row["weight_l1_change"] = l1
        updates.append(row)
        for pair in pref.get("sampled_pairs", []):
            pr = dict(pair)
            pr.update({"passenger": passenger, "session": session_name,
                       "sensitivity": sensitivity_from_name(session_name),
                       "method": pref.get("preference_method"), "update": update_index})
            pairs.append(pr)
    return updates, pairs


def ensure_numeric(df: pd.DataFrame, cols: Iterable[str]) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")


def write_plots(output: Path, updates_df: pd.DataFrame, eval_summary: pd.DataFrame,
                pair_df: pd.DataFrame, session_summary: pd.DataFrame) -> None:
    plot_dir = output / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Final learned passenger weights (speed/MISC/acceleration sum to one).
    learned_cols = [c for c in [f"final_pref_w_{k}" for k in ("speed", "sickness", "acceleration")]
                    if c in session_summary.columns]
    if learned_cols and not session_summary.empty:
        ax = session_summary.set_index("session")[learned_cols].plot(kind="bar", figsize=(13, 6))
        ax.set_ylabel("Learned passenger weight")
        ax.set_title("Final learned passenger weights (sum = 1)")
        ax.legend([c.replace("final_pref_w_", "") for c in learned_cols])
        plt.tight_layout(); plt.savefig(plot_dir / "final_learned_weights.png", dpi=180); plt.close()

    # Effective MPC coefficients, including the fixed TTC group weight.
    effective_cols = [c for c in [f"final_effective_w_{k}" for k in ("speed", "sickness", "acceleration", "ttc")]
                      if c in session_summary.columns]
    if effective_cols and not session_summary.empty:
        ax = session_summary.set_index("session")[effective_cols].plot(kind="bar", figsize=(13, 6))
        ax.set_ylabel("Effective MPC coefficient")
        ax.set_title("Final effective MPC coefficients")
        ax.legend([c.replace("final_effective_w_", "") for c in effective_cols])
        plt.tight_layout(); plt.savefig(plot_dir / "final_effective_mpc_weights.png", dpi=180); plt.close()

    if not updates_df.empty:
        markers = ("o", "s", "^", "D", "v", "P", "X", "<", ">")
        for metric, ylabel, filename in [
            ("mcmc_acceptance_rate", "MCMC acceptance rate", "mcmc_acceptance_by_update.png"),
            ("weight_l1_change", "Weight change", "weight_change_by_update.png")]:
            if metric in updates_df.columns:
                fig, ax = plt.subplots(figsize=(8.3, 4.25))
                for index, (sess, g) in enumerate(updates_df.groupby("session")):
                    g = g.sort_values("update")
                    ax.plot(
                        g["update"], g[metric],
                        marker=markers[index % len(markers)],
                        markersize=7.0,
                        linewidth=2.2,
                        label=display_session_label(sess),
                    )
                ax.set_xlabel("Preference update", fontsize=24)
                ax.set_ylabel(ylabel, fontsize=24)
                ax.tick_params(axis="both", labelsize=20)
                ax.grid(True, alpha=0.25, linewidth=0.7)
                ax.legend(ncol=3, fontsize=18, frameon=False)
                fig.tight_layout(); fig.savefig(plot_dir / filename, dpi=220); plt.close(fig)

        for k in ("speed", "sickness", "acceleration"):
            col = f"pref_w_{k}"
            if col not in updates_df.columns:
                continue
            plt.figure(figsize=(11, 6))
            for sess, g in updates_df.groupby("session"):
                g = g.sort_values("update")
                if g[col].notna().any():
                    plt.plot(g["update"], g[col], marker="o", markersize=3, label=sess)
            plt.xlabel("Preference update"); plt.ylabel(k + " learned weight")
            plt.title(f"{k.capitalize()} learned-weight convergence")
            plt.legend(ncol=3, fontsize=8)
            plt.tight_layout(); plt.savefig(plot_dir / f"learned_weight_{k}_by_update.png", dpi=180); plt.close()

        if "fixed_w_ttc" in updates_df.columns:
            plt.figure(figsize=(11, 4))
            for sess, g in updates_df.groupby("session"):
                g = g.sort_values("update")
                if g["fixed_w_ttc"].notna().any():
                    plt.plot(g["update"], g["fixed_w_ttc"], label=sess)
            plt.xlabel("Preference update"); plt.ylabel("Fixed TTC coefficient")
            plt.title("Fixed TTC coefficient sanity check")
            plt.legend(ncol=3, fontsize=8)
            plt.tight_layout(); plt.savefig(plot_dir / "fixed_ttc_weight_by_update.png", dpi=180); plt.close()

    if not eval_summary.empty:
        for metric, ylabel, filename in [
            ("mean_speed_mps", "Mean speed (m/s)", "evaluation_speed_by_weight.png"),
            ("mean_misc", "Mean MISC", "evaluation_mean_misc_by_weight.png"),
            ("max_misc", "Max MISC", "evaluation_max_misc_by_weight.png"),
            ("rms_acceleration_mps2", "RMS acceleration (m/s²)", "evaluation_rms_accel_by_weight.png"),
            ("minimum_ttc_s", "Minimum TTC (s)", "evaluation_min_ttc_by_weight.png"),
            ("minimum_body_clearance_m", "Minimum body clearance (m)", "evaluation_min_clearance_by_weight.png"),
            ("mean_mpc_ttc_cost", "Mean MPC TTC cost", "evaluation_ttc_cost_by_weight.png"),
            ("mean_emotion", "Mean passenger emotion", "evaluation_mean_emotion_by_weight.png"),
            ("min_emotion", "Mean per-run minimum emotion", "evaluation_min_emotion_by_weight.png"),
            ("safety_override_percentage", "Safety override (%)", "evaluation_override_by_weight.png"),
            ("collision_rate", "Collision rate", "evaluation_collision_by_weight.png")]:
            if metric not in eval_summary.columns:
                continue
            plt.figure(figsize=(11, 6))
            for sess, g in eval_summary.groupby("session"):
                g = g.sort_values("weight_version")
                plt.plot(g["weight_version"], g[metric], marker="o", markersize=3, label=sess)
            plt.xlabel("Weight version"); plt.ylabel(ylabel); plt.title(ylabel + " on fixed-seed evaluations")
            plt.legend(ncol=3, fontsize=8)
            plt.tight_layout(); plt.savefig(plot_dir / filename, dpi=180); plt.close()

    if not pair_df.empty and "preference_basis" in pair_df.columns:
        counts = pair_df["preference_basis"].fillna("unknown").value_counts()
        plt.figure(figsize=(10, 6)); counts.sort_values().plot(kind="barh")
        plt.xlabel("Selected informative pairs"); plt.ylabel("Preference basis")
        plt.title("Preference labels used by learning")
        plt.tight_layout(); plt.savefig(plot_dir / "preference_basis_counts.png", dpi=180); plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-root", required=True, type=Path)
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()

    root = args.experiment_root.resolve()
    if not root.exists():
        raise SystemExit(f"Experiment root not found: {root}")
    output = (args.output_dir or (root / "analysis")).resolve()
    output.mkdir(parents=True, exist_ok=True)

    learning_rows: List[Dict[str, Any]] = []
    evaluation_rows: List[Dict[str, Any]] = []
    update_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []
    state_rows: List[Dict[str, Any]] = []

    sessions = session_dirs(root)
    if not sessions:
        raise SystemExit(f"No passenger sessions found under {root}/passengers/*/sessions/*")

    for session in sessions:
        passenger = session.parents[1].name
        sname = session.name
        learning_rows.extend(collect_learning_runs(session, passenger, sname))
        evaluation_rows.extend(collect_evaluations(session, passenger, sname))
        ups, prs = collect_updates(session, passenger, sname)
        update_rows.extend(ups); pair_rows.extend(prs)
        state_path = session / "session_state.json"
        if state_path.exists():
            st = load_json(state_path)
            sr = {"passenger": passenger, "session": sname,
                  "sensitivity": sensitivity_from_name(sname),
                  "method": st.get("preference_method"),
                  "active_preference_features": ",".join(st.get("learnable_weight_names", [])),
                  "updates_completed": st.get("updates_completed"),
                  "comparison_count": st.get("comparison_count"),
                  "trajectory_count": len(st.get("system_buffer", [])),
                  "k1": st.get("passenger_parameters", {}).get("k1"),
                  "t1_s": st.get("passenger_parameters", {}).get("t1_s")}
            current = st.get("current_weights", {})
            for k, v in current.items():
                sr[f"final_effective_w_{k}"] = v
            if "fixed_ttc_weight" in st:
                learned = normalized_preference_weights(current, st.get("learnable_weight_names"))
                for k, v in learned.items():
                    sr[f"final_pref_w_{k}"] = v
                sr["fixed_w_ttc"] = st["fixed_ttc_weight"]
            state_rows.append(sr)

    learning_df = pd.DataFrame(learning_rows)
    eval_df = pd.DataFrame(evaluation_rows)
    updates_df = pd.DataFrame(update_rows)
    pairs_df = pd.DataFrame(pair_rows)
    states_df = pd.DataFrame(state_rows)

    extra_metrics = ["minimum_body_clearance_m", "mean_mpc_ttc_cost"]
    ensure_numeric(learning_df, METRIC_KEYS[:-1] + extra_metrics + ["total_time_s", "mean_emotion", "min_emotion"])
    ensure_numeric(eval_df, METRIC_KEYS[:-1] + extra_metrics + ["total_time_s", "mean_emotion", "min_emotion", "weight_version"])
    ensure_numeric(updates_df, ["update", "trajectory_count", "mcmc_acceptance_rate", "weight_l1_change", "fixed_w_ttc"] + [f"w_{k}" for k in WEIGHT_KEYS] + [f"pref_w_{k}" for k in ("speed", "sickness", "acceleration")])

    learning_df.to_csv(output / "learning_trajectories.csv", index=False)
    eval_df.to_csv(output / "evaluation_runs.csv", index=False)
    updates_df.to_csv(output / "weights_by_update.csv", index=False)
    pairs_df.to_csv(output / "preference_pairs.csv", index=False)

    if not eval_df.empty:
        eval_df["collision_num"] = eval_df.get("collision", False).astype(float)
        agg_map = {
            "mean_speed_mps": "mean", "mean_misc": "mean", "max_misc": "mean",
            "rms_acceleration_mps2": "mean", "minimum_ttc_s": "mean",
            "safety_override_percentage": "mean", "solver_fallback_percentage": "mean",
            "minimum_body_clearance_m": "mean", "mean_mpc_ttc_cost": "mean",
            "mean_emotion": "mean", "min_emotion": "mean",
            "collision_num": "mean"
        }
        existing = {k:v for k,v in agg_map.items() if k in eval_df.columns}
        eval_summary = eval_df.groupby(["passenger", "session", "sensitivity", "weight_version"], dropna=False).agg(existing).reset_index()
        if "collision_num" in eval_summary.columns:
            eval_summary = eval_summary.rename(columns={"collision_num": "collision_rate"})
        eval_summary.to_csv(output / "evaluation_summary_by_weight.csv", index=False)
    else:
        eval_summary = pd.DataFrame()

    # Learning summary by session.
    session_metrics = []
    if not learning_df.empty:
        for (passenger, sess, sens), g in learning_df.groupby(["passenger", "session", "sensitivity"]):
            row = {"passenger": passenger, "session": sess, "sensitivity": sens,
                   "learning_trajectories": len(g),
                   "collision_rate": float(pd.to_numeric(g["collision"], errors="coerce").fillna(0).mean()) if "collision" in g else float("nan")}
            for c in ["mean_speed_mps", "mean_misc", "max_misc", "rms_acceleration_mps2", "minimum_ttc_s",
                      "minimum_body_clearance_m", "mean_mpc_ttc_cost", "mean_emotion", "min_emotion",
                      "safety_override_percentage", "solver_fallback_percentage"]:
                if c in g:
                    row[c] = g[c].mean()
            session_metrics.append(row)
    session_summary = pd.DataFrame(session_metrics)
    if not states_df.empty:
        session_summary = states_df.merge(session_summary, on=["passenger", "session", "sensitivity"], how="left")

    if not eval_summary.empty:
        initial = eval_summary[eval_summary["weight_version"] == eval_summary["weight_version"].min()].copy()
        final_versions = eval_summary.groupby("session")["weight_version"].max().rename("final_version")
        final = eval_summary.merge(final_versions, on="session")
        final = final[final["weight_version"] == final["final_version"]].copy()
        keep_metrics = [c for c in ["mean_speed_mps", "mean_misc", "max_misc", "rms_acceleration_mps2",
                                    "minimum_ttc_s", "minimum_body_clearance_m", "mean_mpc_ttc_cost",
                                    "mean_emotion", "min_emotion",
                                    "safety_override_percentage", "solver_fallback_percentage",
                                    "collision_rate"] if c in eval_summary.columns]
        initial = initial[["session"] + keep_metrics].rename(columns={c:f"initial_eval_{c}" for c in keep_metrics})
        final = final[["session"] + keep_metrics].rename(columns={c:f"final_eval_{c}" for c in keep_metrics})
        session_summary = session_summary.merge(initial, on="session", how="left").merge(final, on="session", how="left")

    if not pairs_df.empty and "preference_basis" in pairs_df.columns:
        basis_counts = pairs_df.groupby(["passenger", "session", "sensitivity", "preference_basis"]).size().rename("count").reset_index()
        totals = basis_counts.groupby("session")["count"].transform("sum")
        basis_counts["fraction"] = basis_counts["count"] / totals
        basis_counts.to_csv(output / "preference_basis_summary.csv", index=False)
    else:
        basis_counts = pd.DataFrame()

    session_summary.to_csv(output / "session_summary.csv", index=False)

    # Convenience table requested for thesis review: one row per condition with
    # final weights and the initial/final fixed-seed metrics side by side.
    summary_cols = [c for c in [
        "passenger", "session", "sensitivity", "method", "active_preference_features", "k1", "t1_s", "updates_completed",
        "final_pref_w_speed", "final_pref_w_sickness", "final_pref_w_acceleration", "fixed_w_ttc",
        "final_effective_w_speed", "final_effective_w_sickness", "final_effective_w_acceleration", "final_effective_w_ttc",
        "initial_eval_mean_speed_mps", "final_eval_mean_speed_mps",
        "initial_eval_mean_misc", "final_eval_mean_misc",
        "initial_eval_max_misc", "final_eval_max_misc",
        "initial_eval_rms_acceleration_mps2", "final_eval_rms_acceleration_mps2",
        "initial_eval_minimum_ttc_s", "final_eval_minimum_ttc_s",
        "initial_eval_minimum_body_clearance_m", "final_eval_minimum_body_clearance_m",
        "initial_eval_mean_mpc_ttc_cost", "final_eval_mean_mpc_ttc_cost",
        "initial_eval_mean_emotion", "final_eval_mean_emotion",
        "initial_eval_min_emotion", "final_eval_min_emotion",
        "initial_eval_safety_override_percentage", "final_eval_safety_override_percentage",
        "initial_eval_solver_fallback_percentage", "final_eval_solver_fallback_percentage",
        "initial_eval_collision_rate", "final_eval_collision_rate"
    ] if c in session_summary.columns]
    session_summary[summary_cols].to_csv(output / "initial_final_summary.csv", index=False)

    if not updates_df.empty:
        conv_rows = []
        for sess, g in updates_df.groupby("session"):
            g = g.sort_values("update")
            learned = g[g["update"] > 0]
            last = learned.tail(1)
            tail3 = learned.tail(3)
            row = {"session": sess}
            if not last.empty:
                row["final_update"] = int(last.iloc[0]["update"])
                row["final_weight_l1_change"] = safe_float(last.iloc[0].get("weight_l1_change"))
                row["final_mcmc_acceptance_rate"] = safe_float(last.iloc[0].get("mcmc_acceptance_rate"))
            row["mean_last3_weight_l1_change"] = safe_float(tail3["weight_l1_change"].mean()) if "weight_l1_change" in tail3 else float("nan")
            row["mean_last3_mcmc_acceptance_rate"] = safe_float(tail3["mcmc_acceptance_rate"].mean()) if "mcmc_acceptance_rate" in tail3 else float("nan")
            conv_rows.append(row)
        pd.DataFrame(conv_rows).to_csv(output / "convergence_summary.csv", index=False)

    write_plots(output, updates_df, eval_summary, pairs_df, session_summary)

    # Compact markdown report: everything important remains in CSVs; this highlights red flags.
    lines = [f"# Experiment analysis: {root.name}", "",
             f"Sessions: **{len(sessions)}**", f"Learning trajectories parsed: **{len(learning_df)}**",
             f"Evaluation runs parsed: **{len(eval_df)}**", f"Informative preference pairs parsed: **{len(pairs_df)}**", ""]
    if not learning_df.empty:
        collision_count = int(pd.to_numeric(learning_df.get("collision", False), errors="coerce").fillna(0).sum())
        lines += ["## Overall learning metrics", "",
                  f"- Collision trajectories: **{collision_count}/{len(learning_df)} ({100*collision_count/max(1,len(learning_df)):.2f}%)**",
                  f"- Mean speed: **{learning_df['mean_speed_mps'].mean():.3f} m/s**" if "mean_speed_mps" in learning_df else "",
                  f"- Mean MISC: **{learning_df['mean_misc'].mean():.3f}**" if "mean_misc" in learning_df else "",
                  f"- Mean max MISC: **{learning_df['max_misc'].mean():.3f}**" if "max_misc" in learning_df else "",
                  f"- Mean minimum body clearance: **{learning_df['minimum_body_clearance_m'].mean():.3f} m**" if "minimum_body_clearance_m" in learning_df else "",
                  f"- Mean safety override: **{learning_df['safety_override_percentage'].mean():.3f}%**" if "safety_override_percentage" in learning_df else "", ""]
    if not updates_df.empty and "mcmc_acceptance_rate" in updates_df:
        rates = updates_df["mcmc_acceptance_rate"].dropna()
        if not rates.empty:
            lines += ["## MCMC", "", f"- Mean acceptance rate: **{rates.mean():.3f}**",
                      f"- Final-update mean acceptance: **{updates_df.groupby('session').tail(1)['mcmc_acceptance_rate'].mean():.3f}**", ""]
    if not basis_counts.empty:
        overall = pairs_df["preference_basis"].fillna("unknown").value_counts()
        lines += ["## Preference basis", ""] + [f"- {k}: **{int(v)} ({100*v/overall.sum():.1f}%)**" for k,v in overall.items()] + [""]
    lines += ["## Files", "",
              "- `initial_final_summary.csv`: final weights + initial/final fixed-seed metrics",
              "- `convergence_summary.csv`: final/last-3 weight-change and MCMC diagnostics",
              "- `session_summary.csv`: one row per passenger × sensitivity session",
              "- `learning_trajectories.csv`: every learning trajectory",
              "- `weights_by_update.csv`: convergence and MCMC acceptance",
              "- `preference_pairs.csv` / `preference_basis_summary.csv`: informative-query details",
              "- `evaluation_runs.csv` / `evaluation_summary_by_weight.csv`: fixed-seed evaluation results",
              "- `plots/`: weight, performance, safety, and preference figures", ""]
    (output / "report.md").write_text("\n".join(x for x in lines if x != "" or True), encoding="utf-8")
    print(f"Analysis complete: {output}")


if __name__ == "__main__":
    main()
