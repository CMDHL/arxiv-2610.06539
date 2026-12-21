#include "thesis_sim/core.hpp"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace thesis_sim {
namespace {

std::string require_value(int argc, char** argv, int& index, const std::string& flag) {
    if (index + 1 >= argc) throw std::runtime_error(flag + " requires a value");
    return argv[++index];
}

void print_help() {
    std::cout
        << "C++ thesis MPC simulator (pure C++ core)\n\n"
        << "Required for persistent preference learning:\n"
        << "  --passenger NAME --session-name NAME --duration SECONDS\n\n"
        << "Common options:\n"
        << "  --runs K                    Total trajectories (default 1)\n"
        << "  --batch-size K              Concurrent CPU trajectories (default 1)\n"
        << "  --method v|va|vm|vam       MPC cost profile\n"
        << "  --w-speed/--w-sickness/--w-acceleration/--w-ttc VALUE\n"
        << "  --ttc-cost-threshold S    Soft TTC cost horizon (default 5.0 s)\n"
        << "  --k1 VALUE --t1 VALUE      Update session motion-sickness parameters\n"
        << "  --preference-interval L    Wen update interval and pair count\n"
        << "  --seed VALUE               Explicit first seed for this command\n"
        << "  --seed-step VALUE          Seed increment (default from config)\n"
        << "  --evaluation-runs K        Fixed-seed evaluations before learning and after each update\n"
        << "  --reset-preference         Reset the selected session state\n"
        << "  --stream-json              Emit live frames as JSON lines\n"
        << "  --no-progress              Suppress progress messages\n"
        << "  --config PATH              Config file (default config.json)\n"
        << "  --experiment-root PATH     Override experiment root\n"
        << "\nNo Python code is executed by this program. Images are generated only\n"
        << "on demand by visualize_experiment.py.\n";
}

Object frame_json(const Frame& frame, const Config& config) {
    Array npcs;
    for (const auto& npc : frame.npcs) {
        npcs.emplace_back(Object{{"vehicle_id", npc.vehicle_id}, {"lane_index", npc.lane_index},
                                 {"x_m", npc.x_m}, {"speed_mps", npc.speed_mps},
                                 {"desired_speed_mps", npc.desired_speed_mps},
                                 {"length_m", npc.length_m}, {"width_m", npc.width_m},
                                 {"recycle_count", npc.recycle_count}});
    }
    Array visible;
    for (int id : frame.surrounding_npc_ids) visible.emplace_back(id);
    Array predicted;
    for (const auto& state : frame.predicted_ego) {
        predicted.emplace_back(Object{{"x_m", state.x_m}, {"y_m", state.y_m},
                                      {"yaw_rad", state.yaw_rad}, {"speed_mps", state.speed_mps},
                                      {"steering_rad", state.steering_rad}});
    }
    PassengerOutput passenger;
    if (!frame.passenger_outputs.empty()) passenger = frame.passenger_outputs.front();
    const MethodWeights weights = config.mpc.active_weights();
    return Object{
        {"type", "frame"}, {"time_s", frame.time_s}, {"method", config.mpc.method},
        {"weights", Object{{"speed", weights.speed}, {"sickness", weights.sickness},
                            {"acceleration", weights.acceleration}, {"ttc", weights.ttc}}},
        {"ego", Object{{"x_m", frame.ego.x_m}, {"y_m", frame.ego.y_m},
                        {"yaw_rad", frame.ego.yaw_rad}, {"speed_mps", frame.ego.speed_mps},
                        {"steering_rad", frame.ego.steering_rad}}},
        {"npcs", std::move(npcs)}, {"surrounding_npc_ids", std::move(visible)},
        {"predicted_ego", std::move(predicted)},
        {"motion", Object{{"accel_mps2", frame.motion.longitudinal_accel_mps2},
                           {"lateral_accel_mps2", frame.motion.lateral_accel_mps2},
                           {"yaw_rate_radps", frame.motion.yaw_rate_radps}}},
        {"passenger", Object{{"misc", passenger.misc}, {"conflict_mps2", passenger.conflict_mps2},
                              {"emotion", passenger.emotion}, {"vision_mode", passenger.vision_mode},
                              {"z1", passenger.z1}, {"z2", passenger.z2}}},
        {"mpc", Object{{"objective", frame.objective.total()}, {"speed_cost", frame.objective.speed},
                        {"sickness_cost", frame.objective.sickness},
                        {"acceleration_cost", frame.objective.acceleration},
                        {"ttc_cost", frame.objective.ttc},
                        {"success", frame.mpc_success}, {"fallback", frame.mpc_fallback},
                        {"constraint_margin", std::isfinite(frame.mpc_constraint_margin)
                            ? Json(frame.mpc_constraint_margin) : Json(nullptr)},
                        {"solve_time_s", frame.mpc_solve_time_s}}},
        {"safety", Object{{"override", frame.safety_override}, {"reason", frame.safety_reason},
                           {"minimum_ttc_s", std::isfinite(frame.minimum_ttc_s)
                                ? Json(frame.minimum_ttc_s) : Json(nullptr)}}},
        {"collision", frame.collision},
    };
}

}  // namespace

RunOptions parse_cli(int argc, char** argv) {
    RunOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_help();
            std::exit(0);
        } else if (arg == "--config") options.config_path = require_value(argc, argv, i, arg);
        else if (arg == "--passenger") options.passenger_name = require_value(argc, argv, i, arg);
        else if (arg == "--session-name") options.session_name = require_value(argc, argv, i, arg);
        else if (arg == "--runs") options.runs = std::stoi(require_value(argc, argv, i, arg));
        else if (arg == "--batch-size") options.batch_size = std::stoi(require_value(argc, argv, i, arg));
        else if (arg == "--duration") options.duration_s = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--seed") options.seed = std::stoll(require_value(argc, argv, i, arg));
        else if (arg == "--seed-step") options.seed_step = std::stoll(require_value(argc, argv, i, arg));
        else if (arg == "--k1") options.k1 = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--t1" || arg == "--t1-s") options.t1_s = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--method") options.method = require_value(argc, argv, i, arg);
        else if (arg == "--w-speed") options.w_speed = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--w-sickness") options.w_sickness = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--w-acceleration") options.w_acceleration = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--w-ttc") options.w_ttc = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--ttc-cost-threshold") options.ttc_cost_threshold_s = std::stod(require_value(argc, argv, i, arg));
        else if (arg == "--preference-interval") options.preference_interval = std::stoi(require_value(argc, argv, i, arg));
        else if (arg == "--experiment-root") options.experiment_root = fs::path(require_value(argc, argv, i, arg));
        else if (arg == "--evaluation-runs") options.evaluation_runs = std::stoi(require_value(argc, argv, i, arg));
        else if (arg == "--reset-preference") options.reset_preference = true;
        else if (arg == "--stream-json") options.stream_json = true;
        else if (arg == "--no-progress" || arg == "--quiet") options.progress = false;
        else if (arg == "--no-gui") { /* accepted for compatibility; C++ is no-GUI by default */ }
        else throw std::runtime_error("Unknown argument: " + arg);
    }
    if (options.runs < 1) throw std::runtime_error("--runs must be at least 1");
    if (options.batch_size < 1) throw std::runtime_error("--batch-size must be at least 1");
    if (options.stream_json && (options.runs != 1 || options.batch_size != 1)) {
        throw std::runtime_error("--stream-json requires --runs 1 --batch-size 1");
    }
    if (options.evaluation_runs < -1) throw std::runtime_error("--evaluation-runs must be nonnegative");
    return options;
}

int run_cli(const RunOptions& options, const fs::path&) {
    const fs::path config_path = fs::absolute(options.config_path);
    const fs::path project_root = config_path.parent_path();
    Config base = load_config(config_path);
    if (!options.passenger_name.empty()) base.passenger.name = options.passenger_name;
    if (options.duration_s) base.simulation.duration_s = *options.duration_s;
    if (options.seed_step) base.traffic.seed_step = *options.seed_step;
    if (options.preference_interval) base.preference.update_interval_trajectories = *options.preference_interval;
    if (options.ttc_cost_threshold_s) base.mpc.ttc_cost_threshold_s = *options.ttc_cost_threshold_s;
    if (options.experiment_root) base.simulation.experiment_root = *options.experiment_root;
    if (options.method) base.mpc.method = *options.method;
    MethodWeights selected = base.mpc.active_weights();
    if (options.w_speed) selected.speed = *options.w_speed;
    if (options.w_sickness) selected.sickness = *options.w_sickness;
    if (options.w_acceleration) selected.acceleration = *options.w_acceleration;
    if (options.w_ttc) selected.ttc = *options.w_ttc;
    if (options.w_speed || options.w_sickness || options.w_acceleration || options.w_ttc) {
        if (selected.ttc <= 0.0 || selected.ttc >= 1.0) {
            throw std::runtime_error("Fixed TTC weight must be in (0,1)");
        }
        double preference_total = 0.0;
        if (base.mpc.method == "vam") {
            if (selected.speed <= 0.0 || selected.sickness <= 0.0 || selected.acceleration <= 0.0) {
                throw std::runtime_error("VAM requires positive speed, MISC, and acceleration preference weights");
            }
            preference_total = selected.speed + selected.sickness + selected.acceleration;
        } else if (base.mpc.method == "va") {
            if (selected.speed <= 0.0 || selected.acceleration <= 0.0) {
                throw std::runtime_error("VA requires positive speed and acceleration preference weights");
            }
            if (options.w_sickness && std::abs(*options.w_sickness) > 1e-12) {
                throw std::runtime_error("VA ablation excludes the MISC preference feature; omit --w-sickness or set it to 0");
            }
            selected.sickness = 0.0;
            preference_total = selected.speed + selected.acceleration;
        } else if (base.mpc.method == "vm") {
            if (selected.speed <= 0.0 || selected.sickness <= 0.0) {
                throw std::runtime_error("VM requires positive speed and MISC preference weights");
            }
            if (options.w_acceleration && std::abs(*options.w_acceleration) > 1e-12) {
                throw std::runtime_error("VM ablation excludes the acceleration preference feature; omit --w-acceleration or set it to 0");
            }
            selected.acceleration = 0.0;
            preference_total = selected.speed + selected.sickness;
        } else {
            throw std::runtime_error("Fixed-TTC preference weight overrides are supported only for VA, VM, and VAM");
        }
        const double preference_mass = 1.0 - selected.ttc;
        selected.speed = preference_mass * selected.speed / preference_total;
        if (base.mpc.method == "vam" || base.mpc.method == "vm") {
            selected.sickness = preference_mass * selected.sickness / preference_total;
        }
        if (base.mpc.method == "vam" || base.mpc.method == "va") {
            selected.acceleration = preference_mass * selected.acceleration / preference_total;
        }
        base.mpc.method_weights[base.mpc.method] = selected;
    }
    if (!base.simulation.duration_s) {
        throw std::runtime_error("A finite duration is required; use --duration SECONDS or set simulation.duration_s");
    }
    if (options.session_name.empty()) throw std::runtime_error("--session-name is required");
    base.validate();

    SessionManager session(project_root, base, base.passenger.name, options.session_name,
                           options.reset_preference, options.k1, options.t1_s);

    const int evaluation_runs = options.evaluation_runs >= 0
        ? options.evaluation_runs : (base.evaluation.enabled ? base.evaluation.runs_after_update : 0);

    auto run_fixed_seed_evaluations = [&](int weight_version) {
        if (evaluation_runs <= 0) return;

        Config evaluation_base = session.config_for_next_run();
        std::vector<std::future<RunResult>> evaluation_futures;
        std::vector<fs::path> evaluation_dirs;
        const int evaluation_batch = std::max(1, std::min(options.batch_size, evaluation_runs));

        for (int start = 0; start < evaluation_runs; start += evaluation_batch) {
            const int count = std::min(evaluation_batch, evaluation_runs - start);
            evaluation_futures.clear();
            evaluation_dirs.clear();

            for (int j = 0; j < count; ++j) {
                Config evaluation_config = evaluation_base;
                evaluation_config.traffic.seed = base.evaluation.seed +
                    static_cast<std::int64_t>(start + j) * base.evaluation.seed_step;
                evaluation_dirs.push_back(reserve_run_directory(
                    project_root, evaluation_config, base.passenger.name,
                    options.session_name, start + j, true, weight_version));
                evaluation_futures.push_back(std::async(std::launch::async, [evaluation_config]() mutable {
                    return run_one(evaluation_config);
                }));
            }

            for (int j = 0; j < count; ++j) {
                RunResult evaluation;
                try {
                    evaluation = evaluation_futures[j].get();
                } catch (const std::exception& error) {
                    mark_run_failed(evaluation_dirs[j], error.what());
                    throw;
                }
                const fs::path evaluation_dir = record_run(
                    project_root, evaluation, base.passenger.name, options.session_name,
                    start + j, true, weight_version, evaluation_dirs[j]);
                PreferenceOutcome evaluation_outcome;
                evaluation_outcome.enabled = false;
                evaluation_outcome.reason = "fixed-seed evaluation; excluded from preference learning";
                evaluation_outcome.weights_before = evaluation.config.mpc.active_weights();
                evaluation_outcome.weights_after = evaluation_outcome.weights_before;
                evaluation_outcome.json = Object{
                    {"schema_version", 1}, {"evaluation_run", true},
                    {"eligible_for_learning", false}, {"applied", false},
                    {"reason", evaluation_outcome.reason}, {"weight_version", weight_version},
                    {"weights_before", Object{{"speed", evaluation_outcome.weights_before.speed},
                                               {"sickness", evaluation_outcome.weights_before.sickness},
                                               {"acceleration", evaluation_outcome.weights_before.acceleration},
                                               {"ttc", evaluation_outcome.weights_before.ttc}}},
                    {"weights_after", Object{{"speed", evaluation_outcome.weights_after.speed},
                                              {"sickness", evaluation_outcome.weights_after.sickness},
                                              {"acceleration", evaluation_outcome.weights_after.acceleration},
                                              {"ttc", evaluation_outcome.weights_after.ttc}}},
                };
                write_preference_files(evaluation_dir, evaluation_outcome);
                if (options.progress) {
                    std::cerr << "Evaluation " << evaluation_dir.generic_string() << "\n";
                }
            }
        }
    };

    // For a new/pre-update session, establish the fixed-seed baseline at the
    // initial weights before launching any learning trajectory.  Existing
    // weights_000 output is treated as an already-completed baseline so a
    // resumed command does not duplicate it.
    if (evaluation_runs > 0 && session.update_events_completed() == 0) {
        const fs::path initial_evaluation_dir = session.session_root() / "evaluations" / "weights_000";
        if (!fs::exists(initial_evaluation_dir)) {
            if (options.progress) std::cerr << "Running initial fixed-seed evaluation at weights_000\n";
            run_fixed_seed_evaluations(0);
        }
    }

    int completed_in_command = 0;
    while (completed_in_command < options.runs) {
        const int before_boundary = session.trajectories_until_update();
        const int wave_size = std::min({options.batch_size, options.runs - completed_in_command, before_boundary});
        std::vector<Config> configs;
        std::vector<fs::path> reserved_dirs;
        std::vector<int> session_indices;
        std::vector<std::future<RunResult>> futures;
        configs.reserve(wave_size);
        reserved_dirs.reserve(wave_size);
        session_indices.reserve(wave_size);
        futures.reserve(wave_size);
        const int wave_weight_version = session.update_events_completed();
        for (int local = 0; local < wave_size; ++local) {
            Config config = session.config_for_next_run();
            const int command_index = completed_in_command + local;
            const int session_index = session.next_experiment_index();
            config.traffic.seed = session.reserve_seed(options.seed, command_index);
            const fs::path reserved_dir = reserve_run_directory(
                project_root, config, base.passenger.name, options.session_name,
                session_index, false, wave_weight_version);
            session.associate_seed_with_experiment(config.traffic.seed, reserved_dir);
            configs.push_back(config);
            reserved_dirs.push_back(reserved_dir);
            session_indices.push_back(session_index);
            if (options.progress) {
                std::cerr << "Launching trajectory " << (command_index + 1) << '/' << options.runs
                          << " seed=" << config.traffic.seed << "\n";
            }
            if (options.stream_json) {
                std::cout << boost::json::serialize(Object{
                    {"type", "started"}, {"config", config_to_json(config)},
                    {"passenger_name", config.passenger.name},
                    {"passenger_k1", config.passenger.k1 ? Json(*config.passenger.k1) : Json(nullptr)},
                    {"passenger_t1_s", config.passenger.t1_s ? Json(*config.passenger.t1_s) : Json(nullptr)},
                    {"session_name", options.session_name}, {"traffic_seed", config.traffic.seed}})
                          << '\n' << std::flush;
                futures.push_back(std::async(std::launch::async, [config]() mutable {
                    return run_one(config, [&config](const Frame& frame) {
                        std::cout << boost::json::serialize(frame_json(frame, config)) << '\n' << std::flush;
                    });
                }));
            } else {
                futures.push_back(std::async(std::launch::async, [config]() mutable {
                    return run_one(config);
                }));
            }
        }

        // Commit in deterministic experiment-index order, not worker completion order.
        for (int local = 0; local < wave_size; ++local) {
            RunResult result;
            try {
                result = futures[local].get();
            } catch (const std::exception& error) {
                mark_run_failed(reserved_dirs[local], error.what());
                throw;
            }
            const int session_index = session_indices[local];
            const fs::path experiment_dir = record_run(
                project_root, result, base.passenger.name, options.session_name,
                session_index, false, wave_weight_version, reserved_dirs[local]);
            const bool eligible = result.terminal_state == "completed" || result.terminal_state == "collision";
            PreferenceOutcome outcome = session.commit_trajectory(result, experiment_dir, eligible);
            write_preference_files(experiment_dir, outcome);
            if (options.progress) {
                std::cerr << "Finished " << experiment_dir.generic_string()
                          << " state=" << result.terminal_state
                          << " preference=" << (outcome.applied ? "updated" : "unchanged") << "\n";
            }
            if (options.stream_json) {
                std::cout << boost::json::serialize(Object{
                    {"type", "completed"}, {"experiment_dir", experiment_dir.generic_string()},
                    {"terminal_state", result.terminal_state}, {"terminal_reason", result.terminal_reason},
                    {"preference_alignment", outcome.json}}) << '\n' << std::flush;
            }

            if (outcome.applied && evaluation_runs > 0) {
                run_fixed_seed_evaluations(session.update_events_completed());
            }
        }
        completed_in_command += wave_size;
    }
    return 0;
}

}  // namespace thesis_sim
