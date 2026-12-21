#include "thesis_sim/core.hpp"

#include <nlopt.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace thesis_sim {
namespace {

std::string nlopt_version_string() {
    int major = 0;
    int minor = 0;
    int bugfix = 0;
    nlopt_version(&major, &minor, &bugfix);
    return std::to_string(major) + "." + std::to_string(minor) + "." +
        std::to_string(bugfix);
}

std::string csv_escape_local(const std::string& text) {
    if (text.find_first_of(",\"\n\r") == std::string::npos) return text;
    std::string output = "\"";
    for (char c : text) output += c == '"' ? "\"\"" : std::string(1, c);
    output += '"';
    return output;
}

std::string number_csv(double value) {
    if (!std::isfinite(value)) return "";
    std::ostringstream out;
    out << std::setprecision(10) << value;
    return out.str();
}

// Replay-only geometry does not need solver-grade decimal precision. Seven
// significant digits retain millimetre-scale x resolution even near the end
// of the 1500 m road while materially reducing the two largest CSV logs.
std::string replay_number_csv(double value) {
    if (!std::isfinite(value)) return "";
    std::ostringstream out;
    out << std::setprecision(7) << value;
    return out.str();
}

std::string join_ids(const std::vector<int>& ids) {
    std::ostringstream out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i) out << ';';
        out << ids[i];
    }
    return out.str();
}

Object weights_json_local(const MethodWeights& w) {
    return Object{{"speed", w.speed}, {"sickness", w.sickness}, {"acceleration", w.acceleration},
                  {"ttc", w.ttc}};
}

struct Metrics {
    double mean_speed{0.0};
    double total_time{0.0};
    double rms_accel{0.0};
    double mean_misc{0.0};
    double max_misc{0.0};
    double solver_fallback_pct{0.0};
    double safety_override_pct{0.0};
    double fallback_pct{0.0};
};

Metrics metrics_for(const RunResult& result) {
    Metrics metrics;
    if (result.frames.empty()) return metrics;
    metrics.total_time = result.frames.back().time_s - result.frames.front().time_s;
    if (metrics.total_time > 0.0) {
        double speed_area = 0.0;
        double misc_area = 0.0;
        for (std::size_t i = 1; i < result.frames.size(); ++i) {
            const double dt = result.frames[i].time_s - result.frames[i - 1].time_s;
            speed_area += 0.5 * (result.frames[i - 1].ego.speed_mps + result.frames[i].ego.speed_mps) * dt;
            const double m0 = result.frames[i - 1].passenger_outputs.empty() ? 0.0 : result.frames[i - 1].passenger_outputs.front().misc;
            const double m1 = result.frames[i].passenger_outputs.empty() ? 0.0 : result.frames[i].passenger_outputs.front().misc;
            misc_area += 0.5 * (m0 + m1) * dt;
        }
        metrics.mean_speed = speed_area / metrics.total_time;
        metrics.mean_misc = misc_area / metrics.total_time;
    } else {
        metrics.mean_speed = result.frames.back().ego.speed_mps;
        metrics.mean_misc = result.frames.back().passenger_outputs.empty() ? 0.0 : result.frames.back().passenger_outputs.front().misc;
    }
    double accel_sq = 0.0;
    int fallback = 0;
    int safety = 0;
    int either = 0;
    const int executed = std::max(0, static_cast<int>(result.frames.size()) - 1);
    for (std::size_t i = 0; i < result.frames.size(); ++i) {
        if (!result.frames[i].passenger_outputs.empty()) {
            metrics.max_misc = std::max(metrics.max_misc, result.frames[i].passenger_outputs.front().misc);
        }
        if (i == 0) continue;
        const auto& frame = result.frames[i];
        accel_sq += frame.motion.longitudinal_accel_mps2 * frame.motion.longitudinal_accel_mps2 +
                    frame.motion.lateral_accel_mps2 * frame.motion.lateral_accel_mps2;
        fallback += frame.mpc_fallback ? 1 : 0;
        safety += frame.safety_override ? 1 : 0;
        either += frame.mpc_fallback || frame.safety_override ? 1 : 0;
    }
    if (executed > 0) {
        metrics.rms_accel = std::sqrt(accel_sq / executed);
        metrics.solver_fallback_pct = 100.0 * fallback / executed;
        metrics.safety_override_pct = 100.0 * safety / executed;
        metrics.fallback_pct = 100.0 * either / executed;
    }
    return metrics;
}

fs::path unique_timestamp_dir(const fs::path& root) {
    fs::create_directories(root);
    fs::path candidate = root / timestamp_folder_name();
    int suffix = 1;
    while (fs::exists(candidate)) {
        std::ostringstream name;
        name << candidate.filename().string() << '_' << std::setw(2) << std::setfill('0') << suffix++;
        candidate = root / name.str();
    }
    fs::create_directories(candidate);
    return candidate;
}

void write_status(const fs::path& path, const RunResult& result) {
    write_json_atomic(path, Object{
        {"state", result.terminal_state}, {"reason", result.terminal_reason},
        {"method", result.config.mpc.method}, {"updated_at", now_iso8601()},
        {"frame_count", static_cast<int>(result.frames.size())},
        {"last_completed_time_s", result.frames.empty() ? 0.0 : result.frames.back().time_s},
        {"requested_duration_s", result.config.simulation.duration_s ? Json(*result.config.simulation.duration_s) : Json(nullptr)},
        {"error", nullptr}, {"core", "C++"},
    });
}

std::string json_string_field(const Json& json, const char* key, const std::string& fallback = "") {
    if (!json.is_object()) return fallback;
    auto it = json.as_object().find(key);
    return it != json.as_object().end() && it->value().is_string()
        ? std::string(it->value().as_string().c_str()) : fallback;
}

int json_int_field(const Json& json, const char* key, int fallback = 0) {
    if (!json.is_object()) return fallback;
    auto it = json.as_object().find(key);
    if (it == json.as_object().end()) return fallback;
    if (it->value().is_int64()) return static_cast<int>(it->value().as_int64());
    if (it->value().is_uint64()) return static_cast<int>(it->value().as_uint64());
    return fallback;
}

fs::path run_base(const fs::path& project_root,
                  const Config& config,
                  const std::string& passenger_name,
                  const std::string& session_name,
                  bool evaluation_run,
                  int weight_version) {
    fs::path experiment_root = config.simulation.experiment_root;
    if (experiment_root.is_relative()) experiment_root = fs::absolute(project_root) / experiment_root;
    fs::path base = experiment_root / "passengers" / safe_folder_name(passenger_name) /
                    "sessions" / safe_folder_name(session_name, "session");
    if (evaluation_run) {
        std::ostringstream version;
        version << "weights_" << std::setw(3) << std::setfill('0') << weight_version;
        base /= "evaluations";
        base /= version.str();
    }
    return base;
}

void write_initial_run_files(const fs::path& experiment_dir,
                             const Config& config,
                             const std::string& passenger_name,
                             const std::string& session_name,
                             int session_experiment_index,
                             bool evaluation_run,
                             int weight_version) {
    const MethodWeights weights = config.mpc.active_weights();
    const double k1 = config.passenger.k1.value_or(PassengerModel::defaults_for(passenger_name).first);
    const double t1 = config.passenger.t1_s.value_or(PassengerModel::defaults_for(passenger_name).second);
    Object run_config{
        {"schema_version", 15}, {"created_at", now_iso8601()},
        {"requested_duration_s", config.simulation.duration_s ? Json(*config.simulation.duration_s) : Json(nullptr)},
        {"method", config.mpc.method},
        {"experiment_group", evaluation_run ? "evaluation" : "learning"},
        {"effective_weights", Object{{"v", weights.speed}, {"sickness", weights.sickness}, {"acceleration", weights.acceleration}, {"ttc", weights.ttc}}},
        {"effective_weights_before", Object{{"v", weights.speed}, {"sickness", weights.sickness}, {"acceleration", weights.acceleration}, {"ttc", weights.ttc}}},
        {"passengers", Array{passenger_name}},
        {"effective_passenger_parameters", Object{{"name", passenger_name}, {"k1", k1}, {"t1_s", t1},
                                                    {"importance_lambda", config.passenger.importance_lambda}}},
        {"preference_passenger_name", passenger_name},
        {"launch", Object{{"core", "C++"}, {"optimizer", "NLopt SLSQP"},
                           {"optimizer_version", nlopt_version_string()},
                           {"session_name", session_name},
                           {"session_experiment_index", session_experiment_index},
                           {"evaluation_run", evaluation_run}, {"weight_version", weight_version},
                           {"traffic_seed", config.traffic.seed}}},
        {"config", config_to_json(config)},
    };
    write_json_atomic(experiment_dir / "run_config.json", run_config);
    write_json_atomic(experiment_dir / "status.json", Object{
        {"state", "running"}, {"reason", "experiment reserved and started"},
        {"method", config.mpc.method}, {"updated_at", now_iso8601()},
        {"frame_count", 0}, {"last_completed_time_s", 0.0},
        {"requested_duration_s", config.simulation.duration_s ? Json(*config.simulation.duration_s) : Json(nullptr)},
        {"error", nullptr}, {"core", "C++"},
    });
}

}  // namespace

fs::path reserve_run_directory(const fs::path& project_root,
                               const Config& config,
                               const std::string& passenger_name,
                               const std::string& session_name,
                               int session_experiment_index,
                               bool evaluation_run,
                               int weight_version) {
    const fs::path experiment_dir = unique_timestamp_dir(
        run_base(project_root, config, passenger_name, session_name,
                 evaluation_run, weight_version));
    write_initial_run_files(experiment_dir, config, passenger_name, session_name,
                            session_experiment_index, evaluation_run, weight_version);
    return experiment_dir;
}

void mark_run_failed(const fs::path& experiment_dir, const std::string& reason) {
    write_json_atomic(experiment_dir / "status.json", Object{
        {"state", "failed"}, {"reason", reason}, {"updated_at", now_iso8601()},
        {"frame_count", 0}, {"last_completed_time_s", 0.0},
        {"error", reason}, {"core", "C++"},
    });
}

fs::path record_run(const fs::path& project_root,
                    const RunResult& result,
                    const std::string& passenger_name,
                    const std::string& session_name,
                    int session_experiment_index,
                    bool evaluation_run,
                    int weight_version,
                    const fs::path& reserved_dir) {
    const fs::path experiment_dir = reserved_dir.empty()
        ? reserve_run_directory(project_root, result.config, passenger_name, session_name,
                                session_experiment_index, evaluation_run, weight_version)
        : reserved_dir;
    fs::create_directories(experiment_dir);
    write_initial_run_files(experiment_dir, result.config, passenger_name, session_name,
                            session_experiment_index, evaluation_run, weight_version);
    const MethodWeights weights = result.config.mpc.active_weights();
    const double k1 = result.config.passenger.k1.value_or(PassengerModel::defaults_for(passenger_name).first);
    const double t1 = result.config.passenger.t1_s.value_or(PassengerModel::defaults_for(passenger_name).second);

    std::ofstream simulation(experiment_dir / "simulation_log.csv");
    simulation << "time_s,ego_x_m,ego_y_m,ego_yaw_rad,ego_speed_mps,accel_mps2,steering_rad,yaw_rate_radps,lateral_accel_mps2,minimum_body_clearance_m,minimum_ttc_s,mpc_speed_cost,mpc_sickness_cost,mpc_acceleration_cost,mpc_ttc_cost,mpc_fallback,safety_override,safety_override_reason,mpc_constraint_margin,mpc_solve_time_s,collision,collision_npc_ids,surrounding_npc_ids,passenger_0_misc,passenger_0_conflict_mps2,passenger_0_emotion,passenger_0_vision_mode\n";

    // Compact NPC replay: one row per simulation frame. Static lane, geometry,
    // and desired-speed metadata is stored once in npc_metadata.json instead of
    // repeated for every NPC on every frame. Saved x fully captures recycling.
    std::vector<NPCVehicle> npc_template = result.frames.empty() ? std::vector<NPCVehicle>{} : result.frames.front().npcs;
    std::sort(npc_template.begin(), npc_template.end(), [](const NPCVehicle& a, const NPCVehicle& b) {
        return a.vehicle_id < b.vehicle_id;
    });
    Array npc_metadata;
    for (const auto& npc : npc_template) {
        npc_metadata.emplace_back(Object{{"vehicle_id", npc.vehicle_id}, {"lane_index", npc.lane_index},
                                         {"length_m", npc.length_m}, {"width_m", npc.width_m},
                                         {"desired_speed_mps", npc.desired_speed_mps}});
    }
    write_json_atomic(experiment_dir / "npc_metadata.json", Object{{"schema_version", 1}, {"vehicles", std::move(npc_metadata)}});

    std::ofstream npcs(experiment_dir / "npc_log.csv");
    npcs << "time_s";
    for (const auto& npc : npc_template) {
        const std::string prefix = ",n" + std::to_string(npc.vehicle_id) + "_";
        npcs << prefix << "x_m" << prefix << "speed_mps";
    }
    npcs << '\n';

    // Compact MPC replay: one planning instant per row, retaining only the XY
    // polyline needed by the GUI/offline visualizer.
    std::size_t max_prediction_points = 0;
    for (const auto& frame : result.frames) max_prediction_points = std::max(max_prediction_points, frame.predicted_ego.size());
    std::ofstream mpc_trajectory(experiment_dir / "mpc_trajectory_log.csv");
    mpc_trajectory << "time_s";
    for (std::size_t k = 0; k < max_prediction_points; ++k) {
        mpc_trajectory << ",x" << (k + 1) << ",y" << (k + 1);
    }
    mpc_trajectory << '\n';

    for (const auto& frame : result.frames) {
        const PassengerOutput output = frame.passenger_outputs.empty() ? PassengerOutput{} : frame.passenger_outputs.front();
        simulation
            << number_csv(frame.time_s) << ','
            << number_csv(frame.ego.x_m) << ',' << number_csv(frame.ego.y_m) << ','
            << number_csv(frame.ego.yaw_rad) << ',' << number_csv(frame.ego.speed_mps) << ','
            << number_csv(frame.motion.longitudinal_accel_mps2) << ',' << number_csv(frame.ego.steering_rad) << ','
            << number_csv(frame.motion.yaw_rate_radps) << ',' << number_csv(frame.motion.lateral_accel_mps2) << ','
            << number_csv(frame.minimum_npc_distance_m) << ',' << number_csv(frame.minimum_ttc_s) << ','
            << number_csv(frame.objective.speed) << ',' << number_csv(frame.objective.sickness) << ','
            << number_csv(frame.objective.acceleration) << ',' << number_csv(frame.objective.ttc) << ','
            << (frame.mpc_fallback ? 1 : 0) << ',' << (frame.safety_override ? 1 : 0) << ','
            << csv_escape_local(frame.safety_override ? frame.safety_reason : std::string{}) << ','
            << number_csv(frame.mpc_constraint_margin) << ','
            << number_csv(frame.mpc_solve_time_s) << ',' << (frame.collision ? 1 : 0) << ','
            << csv_escape_local(join_ids(frame.collision_npc_ids)) << ','
            << csv_escape_local(join_ids(frame.surrounding_npc_ids)) << ','
            << number_csv(output.misc) << ',' << number_csv(output.conflict_mps2) << ','
            << number_csv(output.emotion) << ',' << csv_escape_local(output.vision_mode) << '\n';

        std::map<int, NPCVehicle> by_id;
        for (const auto& npc : frame.npcs) by_id.emplace(npc.vehicle_id, npc);
        npcs << number_csv(frame.time_s);
        for (const auto& tmpl : npc_template) {
            auto it = by_id.find(tmpl.vehicle_id);
            const NPCVehicle npc = it == by_id.end() ? tmpl : it->second;
            npcs << ',' << replay_number_csv(npc.x_m) << ',' << replay_number_csv(npc.speed_mps);
        }
        npcs << '\n';

        if (!frame.predicted_ego.empty()) {
            mpc_trajectory << number_csv(frame.time_s);
            for (std::size_t k = 0; k < max_prediction_points; ++k) {
                if (k < frame.predicted_ego.size()) {
                    mpc_trajectory << ',' << replay_number_csv(frame.predicted_ego[k].x_m)
                                   << ',' << replay_number_csv(frame.predicted_ego[k].y_m);
                } else {
                    mpc_trajectory << ",,";
                }
            }
            mpc_trajectory << '\n';
        }
    }
    simulation.close(); npcs.close(); mpc_trajectory.close();
    write_status(experiment_dir / "status.json", result);

    const Metrics metrics = metrics_for(result);
    write_json_atomic(experiment_dir / "experiment_summary.json", Object{
        {"schema_version", 2}, {"completed_at", now_iso8601()},
        {"terminal_state", result.terminal_state}, {"terminal_reason", result.terminal_reason},
        {"method", result.config.mpc.method},
        {"passenger", Object{{"name", passenger_name}, {"k1", k1}, {"t1_s", t1},
                              {"importance_lambda", result.config.passenger.importance_lambda}}},
        {"session_name", session_name}, {"evaluation_run", evaluation_run},
        {"weights_before", weights_json_local(weights)}, {"weights_after", weights_json_local(weights)},
        {"metrics", Object{{"mean_speed_mps", metrics.mean_speed}, {"total_time_s", metrics.total_time},
                            {"rms_acceleration_mps2", metrics.rms_accel}, {"mean_misc", metrics.mean_misc},
                            {"max_misc", metrics.max_misc}, {"solver_fallback_percentage", metrics.solver_fallback_pct},
                            {"safety_override_percentage", metrics.safety_override_pct}, {"fallback_percentage", metrics.fallback_pct}}},
        {"preference_alignment_applied", false}, {"preference_update_reason", "pending session commit"},
        {"core", "C++"},
    });
    return experiment_dir;
}

void write_preference_files(const fs::path& experiment_dir,
                            const PreferenceOutcome& outcome) {
    write_json_atomic(experiment_dir / "preference_alignment.json", outcome.json);
    if (!outcome.json.is_object()) return;
    const auto& object = outcome.json.as_object();
    auto pairs_it = object.find("sampled_pairs");
    if (pairs_it != object.end() && pairs_it->value().is_array()) {
        std::ofstream out(experiment_dir / "preference_informative_pairs.csv");
        out << "pair_id,left_trajectory_id,right_trajectory_id,left_mean_emotion,right_mean_emotion,preferred_trajectory_id,preference,information_score,model_left_preference_probability,delta_speed,delta_sickness,delta_acceleration,delta_ttc,left_min_emotion,right_min_emotion,left_preference_score,right_preference_score,preference_basis,left_collision,right_collision,left_minimum_ttc_s,right_minimum_ttc_s,left_safety_override_fraction,right_safety_override_fraction\n";
        for (const auto& value : pairs_it->value().as_array()) {
            if (!value.is_object()) continue;
            const auto& pair = value.as_object();
            auto string_value = [&](const char* key) {
                auto it = pair.find(key);
                return it != pair.end() && it->value().is_string() ? std::string(it->value().as_string().c_str()) : std::string{};
            };
            auto number_value = [&](const char* key) {
                auto it = pair.find(key);
                if (it == pair.end()) return std::numeric_limits<double>::quiet_NaN();
                if (it->value().is_double()) return it->value().as_double();
                if (it->value().is_int64()) return static_cast<double>(it->value().as_int64());
                return std::numeric_limits<double>::quiet_NaN();
            };
            auto bool_value = [&](const char* key) {
                auto it = pair.find(key);
                return it != pair.end() && it->value().is_bool() && it->value().as_bool();
            };
            std::array<double, 4> delta{NAN, NAN, NAN, NAN};
            auto delta_it = pair.find("delta_reward_features");
            if (delta_it != pair.end() && delta_it->value().is_array()) {
                const auto& a = delta_it->value().as_array();
                for (int i = 0; i < 4 && i < static_cast<int>(a.size()); ++i) {
                    if (a[i].is_double()) delta[i] = a[i].as_double();
                    else if (a[i].is_int64()) delta[i] = static_cast<double>(a[i].as_int64());
                }
            }
            out << csv_escape_local(string_value("pair_id")) << ','
                << csv_escape_local(string_value("left_trajectory_id")) << ','
                << csv_escape_local(string_value("right_trajectory_id")) << ','
                << number_csv(number_value("left_mean_emotion")) << ','
                << number_csv(number_value("right_mean_emotion")) << ','
                << csv_escape_local(string_value("preferred_trajectory_id")) << ','
                << csv_escape_local(string_value("preference")) << ','
                << number_csv(number_value("information_score")) << ','
                << number_csv(number_value("model_left_preference_probability")) << ','
                << number_csv(delta[0]) << ',' << number_csv(delta[1]) << ',' << number_csv(delta[2]) << ',' << number_csv(delta[3]) << ','
                << number_csv(number_value("left_min_emotion")) << ','
                << number_csv(number_value("right_min_emotion")) << ','
                << number_csv(number_value("left_preference_score")) << ','
                << number_csv(number_value("right_preference_score")) << ','
                << csv_escape_local(string_value("preference_basis")) << ','
                << (bool_value("left_collision") ? 1 : 0) << ','
                << (bool_value("right_collision") ? 1 : 0) << ','
                << number_csv(number_value("left_minimum_ttc_s")) << ','
                << number_csv(number_value("right_minimum_ttc_s")) << ','
                << number_csv(number_value("left_safety_override_fraction")) << ','
                << number_csv(number_value("right_safety_override_fraction")) << '\n';
        }
    }

    // Update the compact summary and run config with the actual after-weights.
    const fs::path summary_path = experiment_dir / "experiment_summary.json";
    if (fs::exists(summary_path)) {
        Json summary = read_json(summary_path);
        if (summary.is_object()) {
            summary.as_object()["preference_alignment_applied"] = outcome.applied;
            summary.as_object()["preference_update_reason"] = outcome.reason;
            summary.as_object()["weights_before"] = weights_json_local(outcome.weights_before);
            summary.as_object()["weights_after"] = weights_json_local(outcome.weights_after);
            write_json_atomic(summary_path, summary);
        }
    }
    const fs::path config_path = experiment_dir / "run_config.json";
    if (fs::exists(config_path)) {
        Json config = read_json(config_path);
        if (config.is_object()) {
            config.as_object()["effective_weights_after"] = Object{
                {"v", outcome.weights_after.speed}, {"sickness", outcome.weights_after.sickness},
                {"acceleration", outcome.weights_after.acceleration}, {"ttc", outcome.weights_after.ttc}};
            write_json_atomic(config_path, config);
        }
    }
}

}  // namespace thesis_sim
