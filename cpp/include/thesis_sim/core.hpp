#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/json.hpp>

namespace thesis_sim {
namespace fs = std::filesystem;
using Json = boost::json::value;
using Object = boost::json::object;
using Array = boost::json::array;

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
    Vec3& operator+=(const Vec3& other);
    Vec3& operator-=(const Vec3& other);
    Vec3& operator*=(double scalar);
};
Vec3 operator+(Vec3 a, const Vec3& b);
Vec3 operator-(Vec3 a, const Vec3& b);
Vec3 operator*(Vec3 a, double scalar);
Vec3 operator*(double scalar, Vec3 a);
Vec3 operator/(Vec3 a, double scalar);
double norm(const Vec3& value);
Vec3 cross(const Vec3& a, const Vec3& b);

struct RoadConfig {
    int lane_count{3};
    double lane_width_m{3.6};
    double road_length_m{1500.0};
    std::optional<double> ego_center_y_min_m{-3.6};
    std::optional<double> ego_center_y_max_m{3.6};
    std::vector<double> lane_centers() const;
    double y_min() const;
    double y_max() const;
    double effective_ego_center_y_min(double vehicle_width_m) const;
    double effective_ego_center_y_max(double vehicle_width_m) const;
};

struct VehicleConfig {
    double wheelbase_m{2.8};
    double rear_axle_to_cg_m{1.4};
    double length_m{4.7};
    double width_m{1.9};
    double speed_min_mps{0.0};
    double speed_max_mps{25.0};
    double accel_min_mps2{-4.0};
    double accel_max_mps2{2.2};
    double lateral_accel_max_mps2{2.2};
    double steering_max_rad{0.34};
    double steering_rate_max_radps{0.38};
};

struct TrafficConfig {
    std::int64_t seed{20250722};
    std::int64_t seed_step{1};
    int npc_count{18};
    double desired_speed_min_mps{12.0};
    double desired_speed_max_mps{21.0};
    double idm_time_headway_s{1.5};
    double idm_min_gap_m{3.0};
    double idm_max_accel_mps2{1.4};
    double idm_comfort_brake_mps2{2.0};
    double idm_delta{4.0};
    double population_behind_m{180.0};
    double population_ahead_m{420.0};
    double placement_jitter_fraction{0.08};
    double surrounding_forward_m{120.0};
    double surrounding_rear_m{40.0};
};

struct SVCConfig {
    double tau_vertical_s{5.0};
    double tau_scc_s{7.0};
    double k_a{0.0};
    double k_omega{0.0};
    double k_ac{1.0};
    double k_vc{5.0};
    double k_omega_c{10.0};
    double k_g_vis{0.0};
    double k_omega_vis{10.0};
    double gravity_mps2{9.81};
    double integration_substep_s{0.05};
};

struct PassengerConfig {
    std::string name{"Alice"};
    double importance_lambda{1.0};
    std::optional<double> k1;
    std::optional<double> t1_s;
};

struct MethodWeights {
    double speed{0.0};
    double sickness{0.0};
    double acceleration{0.0};
    double ttc{0.0};
};

struct MPCConfig {
    std::string method{"vam"};
    double dt_s{0.25};
    int horizon_steps{20};
    std::map<std::string, MethodWeights> method_weights;
    double headway_max_distance_m{100.0};
    double ttc_cost_threshold_s{5.0};
    double max_abs_yaw_rad{0.55};
    double feasibility_tolerance{0.03};
    int control_blocks{4};
    int max_solver_evaluations{80};
    double solver_ftol{1e-5};
    double solver_fd_step{1e-4};
    double solver_constraint_tolerance{1e-5};
    MethodWeights active_weights() const;
};

struct SafetyConfig {
    bool enabled{true};
    double trigger_ttc_s{1.5};
    double time_headway_s{2.0};
    double min_gap_m{4.0};
    double idm_accel_mps2{1.0};
    double comfort_brake_mps2{2.5};
    double lateral_buffer_m{0.75};
    double road_margin_m{0.65};
    double lookahead_time_s{1.0};
    double min_lookahead_m{8.0};
    // Stateless safety-override rollout horizon. Planner and override both use
    // the MPC/simulation 0.25 s segment resolution with the same conservative
    // orientation-aware pairwise safety envelope; there is no hidden finer
    // safety sampling interval.
    double override_horizon_s{1.5};
};

struct SimulationConfig {
    std::optional<double> duration_s;
    double dt_s{0.25};
    double ego_initial_x_m{0.0};
    int ego_initial_lane{1};
    double ego_initial_speed_mps{16.0};
    fs::path experiment_root{"experiments"};
    int status_update_period_frames{1};
};

struct PreferenceConfig {
    bool enabled{true};
    std::vector<std::string> methods{"vam", "va", "vm"};
    int update_interval_trajectories{8};
    int informative_weight_samples{512};
    double emotion_tie_tolerance{1e-9};
    double feature_difference_tolerance{1e-8};
    double prior_mean{0.0};
    double prior_std{1.0};
    int mcmc_chains{4};
    int mcmc_burn_in{1000};
    int mcmc_samples{2000};
    int mcmc_thin{2};
    double proposal_std{0.3};
    std::int64_t replay_seed{20260729};
    std::string session_state_filename{"session_state.json"};
};

struct EvaluationConfig {
    bool enabled{false};
    int runs_after_update{0};
    std::int64_t seed{30300000};
    std::int64_t seed_step{1};
};

struct Config {
    RoadConfig road;
    VehicleConfig vehicle;
    TrafficConfig traffic;
    SVCConfig svc;
    PassengerConfig passenger;
    MPCConfig mpc;
    SafetyConfig safety;
    SimulationConfig simulation;
    PreferenceConfig preference;
    EvaluationConfig evaluation;
    void validate() const;
};

Config load_config(const fs::path& path);
Json config_to_json(const Config& config);

struct VehicleState {
    double x_m{0.0};
    double y_m{0.0};
    double yaw_rad{0.0};
    double speed_mps{0.0};
    double steering_rad{0.0};
};

struct VehicleControl {
    double accel_mps2{0.0};
    double steering_rad{0.0};
};

struct VehicleMotion {
    Vec3 inertial_accel_body_mps2;
    Vec3 angular_velocity_body_radps;
    double yaw_rate_radps{0.0};
    double longitudinal_accel_mps2{0.0};
    double lateral_accel_mps2{0.0};
};

struct NPCVehicle {
    int vehicle_id{0};
    int lane_index{0};
    double x_m{0.0};
    double speed_mps{0.0};
    double desired_speed_mps{0.0};
    double length_m{4.7};
    double width_m{1.9};
    int recycle_count{0};
};

// Shared normalized preference penalties used consistently by both MPC and
// preference-alignment trajectory features.
// MISC uses a smooth pre-discomfort warning wall: almost no cost below
// M=0.75, a quintic smoothstep rise over M in [0.75, 1], and a small linear
// severity tail through MISC 10. Thus phi_M(0)=0, phi_M(1)=0.775, phi_M(10)=1.
double normalized_misc_penalty(double misc);

// For headway, use longitudinal separation dx for the proximity penalty and
// lateral separation dy only as a smooth relevance weight exp(-0.5 (dy/W)^2),
// where W is the road lane width. Front influence extends to max_distance_m,
// rear influence extends to 20 m. Among eligible vehicles, select at most the
// four nearest by true center-to-center Euclidean distance sqrt(dx^2 + dy^2).
// Their penalties are summed, so the aggregate can lie in [0, 4].
double normalized_headway_penalty(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    double max_distance_m,
    const std::vector<int>* allowed_vehicle_ids = nullptr);

// Vehicle IDs selected by exactly the same eligibility and top-four rule used
// by normalized_headway_penalty. Used by live/offline visualization so the
// highlighted cars match the headway objective.
std::vector<int> headway_considered_vehicle_ids(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    double max_distance_m,
    const std::vector<int>* allowed_vehicle_ids = nullptr);

// Conservative two-dimensional TTC used by the planner/safety framework. Each
// vehicle pair is represented by a rotated elliptical relative-center envelope
// that fully contains the physical rectangle-overlap region. Entering this
// envelope can therefore happen early (conservative) but cannot happen after a
// true rectangle collision under the same local motion model. Longitudinal,
// lateral, front, rear, and side conflicts are all represented. The second
// return value is the minimum physical bumper clearance inside an ego-heading
// forward corridor and is independent of the TTC envelope.
std::pair<double, double> minimum_2d_ttc_forward_gap(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    const VehicleConfig& vehicle,
    const SafetyConfig& safety);

// Minimum Euclidean clearance between the oriented ego body rectangle and any
// NPC body rectangle. It is exactly 0 when bodies overlap/touch and positive
// otherwise. This is the quantity recorded/reported as body clearance.
double minimum_body_clearance(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    const VehicleConfig& vehicle);

// Smooth [0, 1] TTC penalty used as the fixed planner safety objective.
// phi_T(TTC) = (1 - min(TTC / T_ref, 1))^2 for finite nonnegative TTC,
// and 0 for TTC >= T_ref or no closing conflict.
double normalized_ttc_penalty(double ttc_s, double reference_ttc_s);

class BicycleModel {
public:
    explicit BicycleModel(VehicleConfig config);
    std::pair<VehicleState, VehicleMotion> step(
        const VehicleState& state,
        const VehicleControl& control,
        double dt_s,
        std::optional<double> previous_steering = std::nullopt) const;
private:
    VehicleConfig config_;
    std::array<double, 5> derivative(
        const VehicleState& state,
        const VehicleControl& control) const;
};

class TrafficModel {
public:
    TrafficModel(RoadConfig road, TrafficConfig config, VehicleConfig vehicle,
                 double ego_initial_x_m);
    std::vector<NPCVehicle> vehicles() const;
    std::vector<NPCVehicle> surrounding(const VehicleState& ego) const;
    void step(double dt_s, const VehicleState& ego);
    std::vector<std::vector<NPCVehicle>> predict(
        int horizon_steps, double dt_s, const VehicleState& ego) const;
private:
    RoadConfig road_;
    TrafficConfig config_;
    VehicleConfig vehicle_;
    double ego_initial_x_m_;
    std::vector<NPCVehicle> vehicles_;
    std::map<int, double> lane_spacing_;
    std::vector<NPCVehicle> generate();
    double idm_acceleration(const NPCVehicle& car,
                            const std::optional<NPCVehicle>& leader) const;
    std::optional<NPCVehicle> leader_in_lane(
        const NPCVehicle& car, const std::vector<NPCVehicle>& source) const;
    std::optional<NPCVehicle> ego_leader_for(
        const NPCVehicle& car, const VehicleState& ego) const;
    void recycle_behind(double ego_x_m);
};

struct SVCState {
    Vec3 sensed_vertical;
    Vec3 estimated_vertical;
    Vec3 actual_scc_lp_1;
    Vec3 actual_scc_lp_2;
    Vec3 internal_scc_lp_1;
    Vec3 internal_scc_lp_2;
    Vec3 integrated_accel_conflict;
    Vec3 integrated_vertical_conflict;
    Vec3 integrated_visual_vertical_conflict;
    Vec3 last_estimated_angular_velocity;
};

struct AM2State { double z1{0.0}; double z2{0.0}; };

struct PassengerState {
    SVCState svc;
    AM2State am2;
    double misc{0.0};
    double conflict_mps2{0.0};
    double emotion{0.0};
    std::string vision_mode{"internal"};
};

struct PassengerOutput {
    double misc{0.0};
    double conflict_mps2{0.0};
    double emotion{0.0};
    std::string vision_mode{"internal"};
    double z1{0.0};
    double z2{0.0};
};

class PassengerModel {
public:
    PassengerModel(std::string name, double k1, double t1_s,
                   double importance_lambda, SVCConfig svc_config);
    PassengerState initial_state(const VehicleState& ego) const;
    std::pair<PassengerState, PassengerOutput> step(
        const PassengerState& state,
        const VehicleState& ego,
        const VehicleMotion& motion,
        double dt_s) const;
    const std::string& name() const { return name_; }
    double importance_lambda() const { return importance_lambda_; }
    double k1() const { return k1_; }
    double t1_s() const { return t1_s_; }
    static std::pair<double, double> defaults_for(const std::string& name);
private:
    std::string name_;
    double k1_;
    double t1_s_;
    double importance_lambda_;
    SVCConfig svc_config_;
    std::string initial_vision_mode() const;
    std::string update_vision_mode(const PassengerState& state) const;
    double emotion_score(const VehicleState& ego,
                         const PassengerState& state,
                         const VehicleMotion& motion) const;
    std::pair<SVCState, double> svc_step(
        const SVCState& state,
        const VehicleMotion& motion,
        const std::string& vision_mode,
        double dt_s) const;
    std::pair<AM2State, double> am2_step(
        const AM2State& state, double conflict_mps2, double dt_s) const;
};

struct ObjectiveBreakdown {
    double speed{0.0};
    double sickness{0.0};
    double acceleration{0.0};
    double ttc{0.0};
    double total() const { return speed + sickness + acceleration + ttc; }
};

struct MPCResult {
    VehicleControl control;
    bool success{false};
    bool used_fallback{false};
    std::string message;
    ObjectiveBreakdown objective;
    std::vector<VehicleState> predicted_states;
    std::vector<std::vector<double>> predicted_misc;
    double minimum_constraint_margin{kInf};
};

class MPCController {
public:
    MPCController(const Config& config, const BicycleModel& vehicle_model,
                  const std::vector<PassengerModel>& passengers);
    MPCResult solve(
        const VehicleState& ego,
        const std::vector<PassengerState>& passenger_states,
        const std::vector<NPCVehicle>& current_npcs,
        const std::vector<std::vector<NPCVehicle>>& npc_predictions);
private:
    struct Evaluation {
        std::vector<VehicleState> states;
        std::vector<VehicleMotion> motions;
        std::vector<std::vector<double>> misc;
        std::vector<VehicleControl> controls;
        ObjectiveBreakdown objective;
        std::vector<double> margins;
    };
    const Config& config_;
    const BicycleModel& vehicle_model_;
    const std::vector<PassengerModel>& passengers_;
    struct SolverContext;
    std::vector<double> initial_decision(const VehicleState& ego) const;
    std::vector<double> warm_start_decision(const VehicleState& ego) const;
    std::vector<VehicleControl> expand_decision(const std::vector<double>& decision) const;
    std::vector<double> previous_optimal_decision_;
    Evaluation evaluate(const std::vector<double>& decision,
                        const VehicleState& ego,
                        const std::vector<PassengerState>& passenger_states,
                        const std::vector<NPCVehicle>& current_npcs,
                        const std::vector<std::vector<NPCVehicle>>& npc_predictions) const;
    static double nlopt_objective(unsigned n, const double* x, double* gradient, void* data);
    static void nlopt_constraints(unsigned m, double* result, unsigned n,
                                  const double* x, double* gradient, void* data);
};

struct SafetyResult {
    VehicleControl control;
    bool triggered{false};
    std::string reason{"no imminent danger"};
    double minimum_ttc_s{kInf};
};

class SafetySupervisor {
public:
    SafetySupervisor(const Config& config, const BicycleModel& vehicle_model);
    SafetyResult apply(
        const VehicleState& ego,
        const VehicleControl& proposed,
        const std::vector<NPCVehicle>& current_npcs,
        const std::vector<VehicleState>& proposed_trajectory,
        const std::vector<std::vector<NPCVehicle>>& npc_predictions) const;
private:
    const Config& config_;
    const BicycleModel& vehicle_model_;
    std::pair<double, double> minimum_2d_ttc_forward_gap(
        const VehicleState& ego,
        const std::vector<NPCVehicle>& npcs) const;
    VehicleControl safe_control(
        const VehicleState& ego,
        const VehicleControl& proposed,
        const std::vector<NPCVehicle>& current_npcs,
        const std::vector<std::vector<NPCVehicle>>& npc_predictions,
        std::string* detail) const;
};

struct Frame {
    double time_s{0.0};
    VehicleState ego;
    std::vector<NPCVehicle> npcs;
    std::vector<int> surrounding_npc_ids;
    std::vector<VehicleState> predicted_ego;
    VehicleMotion motion;
    std::vector<PassengerOutput> passenger_outputs;
    ObjectiveBreakdown objective;
    bool mpc_success{true};
    bool mpc_fallback{false};
    bool safety_override{false};
    std::string safety_reason{"initial frame"};
    double minimum_ttc_s{kInf};
    double mpc_constraint_margin{kInf};
    double mpc_solve_time_s{0.0};
    double minimum_npc_distance_m{kInf};  // physical oriented-body clearance (legacy field name)
    bool collision{false};
    std::vector<int> collision_npc_ids;
};

struct RunResult {
    Config config;
    std::vector<Frame> frames;
    std::string terminal_state{"completed"};
    std::string terminal_reason{"requested duration reached"};
};

struct TrajectoryStatistics {
    std::string trajectory_id;
    std::string experiment_path;
    double start_time_s{0.0};
    double end_time_s{0.0};
    int frame_count{0};
    double mean_emotion{0.0};
    double min_emotion{0.0};
    std::array<double, 4> reward_features{};
    double mean_speed_mps{0.0};
    double rms_acceleration_mps2{0.0};
    double mean_misc{0.0};
    double max_misc{0.0};
    bool collision{false};
    double minimum_ttc_s{kInf};
    double solver_fallback_percentage{0.0};
    double safety_override_percentage{0.0};
};

struct PreferenceOutcome {
    bool enabled{false};
    bool update_boundary{false};
    bool applied{false};
    std::string reason;
    MethodWeights weights_before;
    MethodWeights weights_after;
    int system_buffer_size{0};
    int candidate_pair_count{0};
    int sampled_pair_count{0};
    int new_non_tie_comparisons{0};
    double mcmc_acceptance_rate{0.0};
    Json json;
};

class SessionManager {
public:
    SessionManager(const fs::path& project_root,
                   const Config& base_config,
                   std::string passenger_name,
                   std::string session_name,
                   bool reset,
                   std::optional<double> k1_override,
                   std::optional<double> t1_override);
    Config config_for_next_run() const;
    int next_experiment_index() const;
    std::int64_t reserve_seed(std::optional<std::int64_t> explicit_seed,
                              int command_offset);
    void associate_seed_with_experiment(std::int64_t seed,
                                        const fs::path& experiment_dir);
    int completed_trajectory_count() const;
    int trajectories_until_update() const;
    int update_events_completed() const;
    const fs::path& session_root() const { return session_root_; }
    PreferenceOutcome commit_trajectory(const RunResult& result,
                                        const fs::path& experiment_dir,
                                        bool eligible_for_learning = true);
private:
    fs::path project_root_;
    Config base_config_;
    std::string passenger_name_;
    std::string session_name_;
    fs::path session_root_;
    fs::path state_path_;
    Object state_;
    void load_or_create(bool reset,
                        std::optional<double> k1_override,
                        std::optional<double> t1_override);
    void persist() const;
    MethodWeights current_weights() const;
    std::vector<TrajectoryStatistics> system_buffer() const;
    std::vector<std::vector<double>> query_weight_samples(int event_index) const;
};

struct RunOptions {
    fs::path config_path{"config.json"};
    std::string passenger_name;
    std::string session_name;
    int runs{1};
    int batch_size{1};
    std::optional<double> duration_s;
    std::optional<std::int64_t> seed;
    std::optional<std::int64_t> seed_step;
    std::optional<double> k1;
    std::optional<double> t1_s;
    std::optional<std::string> method;
    std::optional<double> w_speed;
    std::optional<double> w_sickness;
    std::optional<double> w_acceleration;
    std::optional<double> w_ttc;
    std::optional<double> ttc_cost_threshold_s;
    std::optional<int> preference_interval;
    std::optional<fs::path> experiment_root;
    bool reset_preference{false};
    bool stream_json{false};
    bool progress{true};
    int evaluation_runs{-1};
};

RunResult run_one(Config config,
                  const std::function<void(const Frame&)>& frame_callback = {});
fs::path reserve_run_directory(const fs::path& project_root,
                               const Config& config,
                               const std::string& passenger_name,
                               const std::string& session_name,
                               int session_experiment_index,
                               bool evaluation_run,
                               int weight_version);
void mark_run_failed(const fs::path& experiment_dir, const std::string& reason);
fs::path record_run(const fs::path& project_root,
                    const RunResult& result,
                    const std::string& passenger_name,
                    const std::string& session_name,
                    int session_experiment_index,
                    bool evaluation_run,
                    int weight_version,
                    const fs::path& reserved_dir = {});
void write_preference_files(const fs::path& experiment_dir,
                            const PreferenceOutcome& outcome);
RunOptions parse_cli(int argc, char** argv);
int run_cli(const RunOptions& options, const fs::path& executable_path);

std::string now_iso8601();
std::string timestamp_folder_name();
std::string safe_folder_name(const std::string& value,
                             const std::string& fallback = "session");
void write_json_atomic(const fs::path& path, const Json& value);
Json read_json(const fs::path& path);

}  // namespace thesis_sim
