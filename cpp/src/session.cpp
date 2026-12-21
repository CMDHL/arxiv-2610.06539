#include "thesis_sim/core.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace thesis_sim {
namespace {

constexpr int kStateSchemaVersion = 10;

const Object& require_object(const Object& object, const char* key) {
    auto it = object.find(key);
    if (it == object.end() || !it->value().is_object()) {
        throw std::runtime_error(std::string("Session state missing object: ") + key);
    }
    return it->value().as_object();
}

Object& ensure_object(Object& object, const char* key) {
    auto it = object.find(key);
    if (it == object.end() || !it->value().is_object()) {
        object[key] = Object{};
    }
    return object[key].as_object();
}

Array& ensure_array(Object& object, const char* key) {
    auto it = object.find(key);
    if (it == object.end() || !it->value().is_array()) {
        object[key] = Array{};
    }
    return object[key].as_array();
}

double number_or(const Object& object, const char* key, double fallback) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return fallback;
    if (it->value().is_double()) return it->value().as_double();
    if (it->value().is_int64()) return static_cast<double>(it->value().as_int64());
    if (it->value().is_uint64()) return static_cast<double>(it->value().as_uint64());
    return fallback;
}

std::int64_t integer_or(const Object& object, const char* key, std::int64_t fallback) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return fallback;
    if (it->value().is_int64()) return it->value().as_int64();
    if (it->value().is_uint64()) return static_cast<std::int64_t>(it->value().as_uint64());
    if (it->value().is_double()) return static_cast<std::int64_t>(it->value().as_double());
    return fallback;
}

std::string string_or(const Object& object, const char* key, const std::string& fallback) {
    auto it = object.find(key);
    if (it == object.end() || !it->value().is_string()) return fallback;
    return std::string(it->value().as_string().c_str());
}


bool bool_or(const Object& object, const char* key, bool fallback) {
    auto it = object.find(key);
    if (it == object.end() || !it->value().is_bool()) return fallback;
    return it->value().as_bool();
}
Object weights_object(const MethodWeights& w) {
    return Object{{"speed", w.speed}, {"sickness", w.sickness}, {"acceleration", w.acceleration},
                  {"ttc", w.ttc}};
}

struct PreferenceFeatureSpec {
    std::vector<int> indices;
    std::vector<std::string> names;
};

PreferenceFeatureSpec preference_feature_spec(const std::string& method) {
    if (method == "va") return PreferenceFeatureSpec{{0, 2}, {"speed", "acceleration"}};
    if (method == "vm") return PreferenceFeatureSpec{{0, 1}, {"speed", "sickness"}};
    if (method == "vam") return PreferenceFeatureSpec{{0, 1, 2}, {"speed", "sickness", "acceleration"}};
    if (method == "v") return PreferenceFeatureSpec{{0}, {"speed"}};
    throw std::runtime_error("Unknown preference feature set for method: " + method);
}

Array string_array_json(const std::vector<std::string>& values) {
    Array result;
    for (const auto& value : values) result.emplace_back(value);
    return result;
}

std::vector<std::string> string_array_from_json(const Json& value) {
    std::vector<std::string> result;
    if (!value.is_array()) return result;
    for (const auto& item : value.as_array()) {
        if (item.is_string()) result.emplace_back(item.as_string().c_str());
    }
    return result;
}

double weight_component(const MethodWeights& w, int index) {
    if (index == 0) return w.speed;
    if (index == 1) return w.sickness;
    if (index == 2) return w.acceleration;
    throw std::runtime_error("Invalid preference feature index");
}

void set_weight_component(MethodWeights& w, int index, double value) {
    if (index == 0) w.speed = value;
    else if (index == 1) w.sickness = value;
    else if (index == 2) w.acceleration = value;
    else throw std::runtime_error("Invalid preference feature index");
}

Object learnable_weights_object(const MethodWeights& w, const PreferenceFeatureSpec& spec) {
    constexpr double epsilon = 1e-12;
    double sum = 0.0;
    for (int index : spec.indices) sum += std::max(0.0, weight_component(w, index));
    sum = std::max(sum, epsilon);
    Object result;
    for (std::size_t i = 0; i < spec.indices.size(); ++i) {
        result[spec.names[i]] = std::max(0.0, weight_component(w, spec.indices[i])) / sum;
    }
    return result;
}

MethodWeights grouped_normalized(MethodWeights w, double fixed_ttc_weight,
                                 const PreferenceFeatureSpec& spec) {
    constexpr double epsilon = 1e-12;
    const double fixed = std::clamp(fixed_ttc_weight, epsilon, 1.0 - epsilon);
    MethodWeights result{0.0, 0.0, 0.0, fixed};
    double preference_sum = 0.0;
    for (int index : spec.indices) preference_sum += std::max(weight_component(w, index), epsilon);
    const double preference_mass = 1.0 - fixed;
    for (int index : spec.indices) {
        const double normalized = std::max(weight_component(w, index), epsilon) / preference_sum;
        set_weight_component(result, index, preference_mass * normalized);
    }
    return result;
}

std::vector<double> learnable_weights(const MethodWeights& effective,
                                      const PreferenceFeatureSpec& spec) {
    constexpr double epsilon = 1e-12;
    double sum = 0.0;
    for (int index : spec.indices) sum += std::max(0.0, weight_component(effective, index));
    sum = std::max(sum, epsilon);
    std::vector<double> result;
    result.reserve(spec.indices.size());
    for (int index : spec.indices) result.push_back(std::max(0.0, weight_component(effective, index)) / sum);
    return result;
}

MethodWeights effective_weights_from_learnable(const std::vector<double>& learned,
                                                double fixed_ttc_weight,
                                                const PreferenceFeatureSpec& spec) {
    if (learned.size() != spec.indices.size()) {
        throw std::runtime_error("Learned preference vector dimension does not match active feature set");
    }
    const double fixed = std::clamp(fixed_ttc_weight, 1e-12, 1.0 - 1e-12);
    const double preference_mass = 1.0 - fixed;
    MethodWeights result{0.0, 0.0, 0.0, fixed};
    for (std::size_t i = 0; i < learned.size(); ++i) {
        set_weight_component(result, spec.indices[i], preference_mass * learned[i]);
    }
    return result;
}

std::vector<double> preference_features(const std::array<double, 4>& features,
                                        const PreferenceFeatureSpec& spec) {
    std::vector<double> result;
    result.reserve(spec.indices.size());
    for (int index : spec.indices) result.push_back(features[static_cast<std::size_t>(index)]);
    return result;
}

std::vector<double> softmax(const std::vector<double>& latent) {
    if (latent.empty()) throw std::runtime_error("Softmax requires at least one preference feature");
    const double m = *std::max_element(latent.begin(), latent.end());
    std::vector<double> result(latent.size(), 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = std::exp(latent[i] - m);
        sum += result[i];
    }
    for (double& value : result) value /= sum;
    return result;
}

double sigmoid_stable(double x) {
    if (x >= 0.0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::runtime_error("Preference vector dimension mismatch");
    double value = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) value += a[i] * b[i];
    return value;
}

std::vector<double> subtract(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::runtime_error("Preference vector dimension mismatch");
    std::vector<double> result(a.size(), 0.0);
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = a[i] - b[i];
    return result;
}

double vector_norm(const std::vector<double>& values) {
    return std::sqrt(dot(values, values));
}

double time_average(const std::vector<double>& values, const std::vector<double>& time) {
    if (values.empty()) return 0.0;
    if (values.size() == 1 || time.back() <= time.front()) return values.back();
    double area = 0.0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        area += 0.5 * (values[i - 1] + values[i]) * (time[i] - time[i - 1]);
    }
    return area / (time.back() - time.front());
}

TrajectoryStatistics statistics_for(const RunResult& result, const fs::path& experiment_dir) {
    if (result.frames.size() < 2) {
        throw std::runtime_error("Preference alignment requires at least one executed frame");
    }
    const auto& cfg = result.config;
    const auto passenger_count = result.frames.front().passenger_outputs.size();
    std::vector<double> times;
    std::vector<double> speeds;
    std::vector<double> mean_misc_by_frame;
    times.reserve(result.frames.size());
    speeds.reserve(result.frames.size());
    mean_misc_by_frame.reserve(result.frames.size());
    double max_misc = 0.0;
    for (const auto& frame : result.frames) {
        times.push_back(frame.time_s);
        speeds.push_back(frame.ego.speed_mps);
        double frame_misc = 0.0;
        for (const auto& output : frame.passenger_outputs) {
            frame_misc += output.misc;
            max_misc = std::max(max_misc, output.misc);
        }
        mean_misc_by_frame.push_back(passenger_count ? frame_misc / passenger_count : 0.0);
    }

    double emotion_sum = 0.0;
    double min_emotion = 0.0;
    bool have_emotion = false;
    double speed_feature = 0.0;
    double sickness_feature = 0.0;
    double acceleration_cost = 0.0;
    double ttc_cost = 0.0;
    double acceleration_sq = 0.0;
    int fallback_count = 0;
    int safety_count = 0;
    bool any_collision = false;
    double minimum_ttc = kInf;
    const double lambda = cfg.passenger.importance_lambda;
    const int executed_count = static_cast<int>(result.frames.size()) - 1;
    for (std::size_t i = 1; i < result.frames.size(); ++i) {
        const auto& frame = result.frames[i];
        if (!frame.passenger_outputs.empty()) {
            const double emotion = lambda * frame.passenger_outputs.front().emotion;
            emotion_sum += emotion;
            if (!have_emotion || emotion < min_emotion) min_emotion = emotion;
            have_emotion = true;
            sickness_feature -= lambda * normalized_misc_penalty(frame.passenger_outputs.front().misc);
        }
        const double speed_error = (cfg.vehicle.speed_max_mps - frame.ego.speed_mps) / cfg.vehicle.speed_max_mps;
        speed_feature -= speed_error * speed_error;
        const double longitudinal_scale = frame.motion.longitudinal_accel_mps2 >= 0.0
            ? cfg.vehicle.accel_max_mps2 : std::abs(cfg.vehicle.accel_min_mps2);
        acceleration_cost += 0.5 * (
            std::pow(frame.motion.longitudinal_accel_mps2 / longitudinal_scale, 2.0) +
            std::pow(frame.motion.lateral_accel_mps2 / cfg.vehicle.lateral_accel_max_mps2, 2.0));
        ttc_cost += normalized_ttc_penalty(frame.minimum_ttc_s, cfg.mpc.ttc_cost_threshold_s);
        acceleration_sq += frame.motion.longitudinal_accel_mps2 * frame.motion.longitudinal_accel_mps2 +
                           frame.motion.lateral_accel_mps2 * frame.motion.lateral_accel_mps2;
        fallback_count += frame.mpc_fallback ? 1 : 0;
        safety_count += frame.safety_override ? 1 : 0;
        any_collision = any_collision || frame.collision;
        minimum_ttc = std::min(minimum_ttc, frame.minimum_ttc_s);
    }

    TrajectoryStatistics stats;
    stats.trajectory_id = experiment_dir.filename().string();
    stats.experiment_path = experiment_dir.generic_string();
    stats.start_time_s = result.frames[1].time_s;
    stats.end_time_s = result.frames.back().time_s;
    stats.frame_count = executed_count;
    stats.mean_emotion = emotion_sum / std::max(1, executed_count);
    stats.min_emotion = have_emotion ? min_emotion : 0.0;
    stats.reward_features = {speed_feature, sickness_feature, -acceleration_cost, -ttc_cost};
    stats.mean_speed_mps = time_average(speeds, times);
    stats.rms_acceleration_mps2 = std::sqrt(acceleration_sq / std::max(1, executed_count));
    stats.mean_misc = time_average(mean_misc_by_frame, times);
    stats.max_misc = max_misc;
    stats.collision = any_collision || result.terminal_state == "collision";
    // A collision terminates the trajectory early. Preference alignment uses
    // cumulative reward features, so an uncorrected collision trajectory would
    // receive artificially small magnitudes simply because fewer frames were
    // executed. Extrapolate its observed cumulative feature rate to the requested
    // nominal duration: r_scaled = r_observed * T_nominal / T_observed.
    if (stats.collision && cfg.simulation.duration_s && *cfg.simulation.duration_s > 0.0) {
        const double observed_duration_s = executed_count * cfg.simulation.dt_s;
        const double nominal_duration_s = *cfg.simulation.duration_s;
        if (observed_duration_s > 1e-12 && observed_duration_s < nominal_duration_s) {
            const double duration_scale = nominal_duration_s / observed_duration_s;
            for (double& feature : stats.reward_features) feature *= duration_scale;
        }
    }
    stats.minimum_ttc_s = minimum_ttc;
    stats.solver_fallback_percentage = 100.0 * fallback_count / std::max(1, executed_count);
    stats.safety_override_percentage = 100.0 * safety_count / std::max(1, executed_count);
    return stats;
}

Object statistics_json(const TrajectoryStatistics& s) {
    Array features;
    for (double value : s.reward_features) features.emplace_back(value);
    return Object{
        {"trajectory_id", s.trajectory_id}, {"experiment_path", s.experiment_path},
        {"start_time_s", s.start_time_s}, {"end_time_s", s.end_time_s},
        {"frame_count", s.frame_count}, {"mean_emotion", s.mean_emotion},
        {"min_emotion", s.min_emotion},
        {"reward_features", std::move(features)},
        {"mean_speed_mps", s.mean_speed_mps},
        {"rms_acceleration_mps2", s.rms_acceleration_mps2},
        {"mean_misc", s.mean_misc}, {"max_misc", s.max_misc},
        {"collision", s.collision},
        {"minimum_ttc_s", std::isfinite(s.minimum_ttc_s) ? Json(s.minimum_ttc_s) : Json(nullptr)},
        {"solver_fallback_percentage", s.solver_fallback_percentage},
        {"safety_override_percentage", s.safety_override_percentage},
    };
}

TrajectoryStatistics statistics_from_json(const Object& o) {
    TrajectoryStatistics s;
    s.trajectory_id = string_or(o, "trajectory_id", "");
    s.experiment_path = string_or(o, "experiment_path", "");
    s.start_time_s = number_or(o, "start_time_s", 0.0);
    s.end_time_s = number_or(o, "end_time_s", 0.0);
    s.frame_count = static_cast<int>(integer_or(o, "frame_count", 0));
    s.mean_emotion = number_or(o, "mean_emotion", 0.0);
    // Old session states predate min_emotion.  Falling back to mean_emotion is
    // harmless for Alice/Bob and Zoey has no legacy sessions in that schema.
    s.min_emotion = number_or(o, "min_emotion", s.mean_emotion);
    if (auto it = o.find("reward_features"); it != o.end() && it->value().is_array()) {
        const auto& a = it->value().as_array();
        for (std::size_t i = 0; i < std::min<std::size_t>(4, a.size()); ++i) {
            if (a[i].is_double()) s.reward_features[i] = a[i].as_double();
            else if (a[i].is_int64()) s.reward_features[i] = static_cast<double>(a[i].as_int64());
        }
    } else {
        // Migration from the Python schema used before the C++ core.
        s.reward_features = {
            number_or(o, "speed_reward_feature", 0.0),
            number_or(o, "sickness_reward_feature", 0.0),
            number_or(o, "acceleration_reward_feature", 0.0),
            number_or(o, "ttc_reward_feature", 0.0),
        };
    }
    s.mean_speed_mps = number_or(o, "mean_speed_mps", 0.0);
    s.rms_acceleration_mps2 = number_or(o, "rms_acceleration_mps2", 0.0);
    s.mean_misc = number_or(o, "mean_misc", 0.0);
    s.max_misc = number_or(o, "max_misc", 0.0);
    s.collision = bool_or(o, "collision", false);
    s.minimum_ttc_s = number_or(o, "minimum_ttc_s", kInf);
    s.solver_fallback_percentage = number_or(o, "solver_fallback_percentage", 0.0);
    s.safety_override_percentage = number_or(o, "safety_override_percentage", 0.0);
    return s;
}

std::string canonical_pair_id(const std::string& left, const std::string& right) {
    return left < right ? left + "_vs_" + right : right + "_vs_" + left;
}

double log_posterior(const std::vector<double>& latent,
                     const std::vector<std::vector<double>>& deltas,
                     const PreferenceConfig& preference) {
    double value = 0.0;
    for (double component : latent) {
        const double centered = (component - preference.prior_mean) / preference.prior_std;
        value -= 0.5 * centered * centered;
    }
    const auto weights = softmax(latent);
    for (const auto& delta : deltas) {
        const double x = dot(weights, delta);
        value -= x >= 0.0 ? std::log1p(std::exp(-x)) : -x + std::log1p(std::exp(x));
    }
    return value;
}

struct PosteriorResult {
    MethodWeights mean_weights;
    std::vector<double> final_latent;
    std::vector<std::vector<double>> query_samples;
    double acceptance_rate{0.0};
    int retained_sample_count{0};
};

PosteriorResult sample_posterior(const std::vector<std::vector<double>>& deltas,
                                 const PreferenceConfig& preference,
                                 std::vector<double> initial,
                                 int update_index,
                                 double fixed_ttc_weight,
                                 const PreferenceFeatureSpec& spec) {
    if (initial.size() != spec.indices.size()) {
        throw std::runtime_error("Initial MCMC latent dimension does not match active preference features");
    }
    std::vector<std::vector<double>> retained;
    double acceptance_sum = 0.0;
    const int iterations = preference.mcmc_burn_in + preference.mcmc_samples * preference.mcmc_thin;
    for (int chain = 0; chain < preference.mcmc_chains; ++chain) {
        std::mt19937_64 rng(static_cast<std::uint64_t>(
            preference.replay_seed + static_cast<std::int64_t>(update_index) * 100003 + chain * 1009));
        std::normal_distribution<double> prior(preference.prior_mean, preference.prior_std);
        std::normal_distribution<double> proposal(0.0, preference.proposal_std);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        std::vector<double> current = initial;
        if (chain != 0) {
            for (double& component : current) component = prior(rng);
        }
        double current_log = log_posterior(current, deltas, preference);
        int accepted = 0;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            std::vector<double> candidate = current;
            for (double& component : candidate) component += proposal(rng);
            const double candidate_log = log_posterior(candidate, deltas, preference);
            if (std::log(std::max(unit(rng), 1e-15)) < std::min(0.0, candidate_log - current_log)) {
                current = std::move(candidate);
                current_log = candidate_log;
                ++accepted;
            }
            if (iteration >= preference.mcmc_burn_in &&
                (iteration - preference.mcmc_burn_in) % preference.mcmc_thin == 0) {
                retained.push_back(current);
            }
        }
        acceptance_sum += static_cast<double>(accepted) / std::max(1, iterations);
    }
    if (retained.empty()) throw std::runtime_error("MCMC retained no samples");

    std::vector<double> latent_mean(spec.indices.size(), 0.0);
    std::vector<double> weight_mean(spec.indices.size(), 0.0);
    std::vector<std::vector<double>> normalized_samples;
    normalized_samples.reserve(retained.size());
    for (const auto& latent : retained) {
        const auto weights = softmax(latent);
        normalized_samples.push_back(weights);
        for (std::size_t j = 0; j < weights.size(); ++j) {
            latent_mean[j] += latent[j];
            weight_mean[j] += weights[j];
        }
    }
    for (std::size_t j = 0; j < latent_mean.size(); ++j) {
        latent_mean[j] /= retained.size();
        weight_mean[j] /= retained.size();
    }

    const int query_count = std::min<int>(preference.informative_weight_samples, normalized_samples.size());
    std::vector<std::vector<double>> query;
    query.reserve(query_count);
    if (query_count == 1) {
        query.push_back(normalized_samples.front());
    } else {
        for (int i = 0; i < query_count; ++i) {
            const std::size_t index = static_cast<std::size_t>(
                std::llround(i * (normalized_samples.size() - 1.0) / (query_count - 1.0)));
            query.push_back(normalized_samples[index]);
        }
    }

    PosteriorResult result;
    result.mean_weights = effective_weights_from_learnable(weight_mean, fixed_ttc_weight, spec);
    result.final_latent = std::move(latent_mean);
    result.query_samples = std::move(query);
    result.acceptance_rate = acceptance_sum / std::max(1, preference.mcmc_chains);
    result.retained_sample_count = static_cast<int>(retained.size());
    return result;
}

Array vector_json(const std::vector<double>& values) {
    Array result;
    for (double value : values) result.emplace_back(value);
    return result;
}

std::vector<double> vector_from_json(const Json& value, std::size_t expected_size,
                                     std::vector<double> fallback = {}) {
    if (fallback.empty()) fallback.assign(expected_size, 0.0);
    if (fallback.size() != expected_size) fallback.resize(expected_size, 0.0);
    if (!value.is_array() || value.as_array().size() != expected_size) return fallback;
    const auto& array = value.as_array();
    for (std::size_t i = 0; i < expected_size; ++i) {
        if (array[i].is_double()) fallback[i] = array[i].as_double();
        else if (array[i].is_int64()) fallback[i] = static_cast<double>(array[i].as_int64());
        else if (array[i].is_uint64()) fallback[i] = static_cast<double>(array[i].as_uint64());
    }
    return fallback;
}

}  // namespace

SessionManager::SessionManager(const fs::path& project_root,
                               const Config& base_config,
                               std::string passenger_name,
                               std::string session_name,
                               bool reset,
                               std::optional<double> k1_override,
                               std::optional<double> t1_override)
    : project_root_(fs::absolute(project_root)),
      base_config_(base_config),
      passenger_name_(std::move(passenger_name)),
      session_name_(std::move(session_name)) {
    if (passenger_name_.empty()) passenger_name_ = base_config_.passenger.name;
    if (session_name_.empty()) throw std::runtime_error("--session-name is required");
    fs::path experiment_root = base_config_.simulation.experiment_root;
    if (experiment_root.is_relative()) experiment_root = project_root_ / experiment_root;
    session_root_ = experiment_root / "passengers" / safe_folder_name(passenger_name_) /
                    "sessions" / safe_folder_name(session_name_, "session");
    state_path_ = session_root_ / base_config_.preference.session_state_filename;
    fs::create_directories(session_root_);
    load_or_create(reset, k1_override, t1_override);
}

void SessionManager::load_or_create(bool reset,
                                    std::optional<double> k1_override,
                                    std::optional<double> t1_override) {
    const auto defaults = PassengerModel::defaults_for(passenger_name_);

    auto default_parameters = [&]() {
        return Object{{"k1", defaults.first}, {"t1_s", defaults.second},
                      {"importance_lambda", base_config_.passenger.importance_lambda}};
    };

    auto initialize_state = [&](Object parameters,
                                Array seed_history,
                                std::int64_t next_seed_index,
                                std::int64_t next_experiment_index,
                                Array reset_history) {
        const double fixed_ttc_weight = base_config_.mpc.active_weights().ttc;
        const auto feature_spec = preference_feature_spec(base_config_.mpc.method);
        const MethodWeights initial = grouped_normalized(
            base_config_.mpc.active_weights(), fixed_ttc_weight, feature_spec);
        state_ = Object{
            {"schema_version", kStateSchemaVersion},
            {"core", "C++"},
            {"state_format", "cpp_session_v2"},
            {"preference_schedule", "Wen_L_boundary_informative_pairs_v1"},
            {"created_at", now_iso8601()},
            {"updated_at", now_iso8601()},
            {"passenger_name", passenger_name_},
            {"session_name", session_name_},
            {"preference_method", base_config_.mpc.method},
            {"passenger_parameters", std::move(parameters)},
            {"current_weights", weights_object(initial)},
            {"fixed_ttc_weight", initial.ttc},
            {"learnable_weight_names", string_array_json(feature_spec.names)},
            {"next_seed_index", next_seed_index},
            {"next_experiment_index", next_experiment_index},
            {"seed_history", std::move(seed_history)},
            {"system_buffer", Array{}},
            {"posterior_comparisons", Array{}},
            {"sampled_comparisons", Array{}},
            {"runs", Array{}},
            {"updates_completed", 0},
            {"update_events_completed", 0},
        };
        if (!reset_history.empty()) {
            state_["preference_reset_history"] = std::move(reset_history);
        }
    };

    const bool state_exists = fs::exists(state_path_);
    if (!state_exists) {
        initialize_state(default_parameters(), Array{}, 0, 0, Array{});
    } else {
        Json value = read_json(state_path_);
        if (!value.is_object()) throw std::runtime_error("Session state must be a JSON object");
        Object existing = value.as_object();
        const std::string stored_passenger = string_or(existing, "passenger_name", passenger_name_);
        const std::string stored_session = string_or(existing, "session_name", session_name_);
        if (stored_passenger != passenger_name_ || stored_session != session_name_) {
            throw std::runtime_error("Session state belongs to a different passenger/session");
        }

        const bool cpp_shape =
            existing.find("system_buffer") != existing.end() &&
            existing.find("next_seed_index") != existing.end() &&
            existing.find("seed_history") != existing.end() &&
            existing.find("update_events_completed") != existing.end();
        const bool cpp_state = string_or(existing, "core", "") == "C++" || cpp_shape;

        auto infer_next_experiment_index = [](const Object& object) {
            auto explicit_index = object.find("next_experiment_index");
            if (explicit_index != object.end()) {
                return integer_or(object, "next_experiment_index", 0);
            }
            std::int64_t next = 0;
            auto history_it = object.find("seed_history");
            if (history_it != object.end() && history_it->value().is_array()) {
                const auto& history = history_it->value().as_array();
                next = static_cast<std::int64_t>(history.size());
                for (const auto& value_entry : history) {
                    if (!value_entry.is_object()) continue;
                    next = std::max(
                        next,
                        integer_or(value_entry.as_object(), "session_experiment_index", -1) + 1);
                }
            }
            return next;
        };

        if (!reset && !cpp_state) {
            throw std::runtime_error(
                "Legacy Python session state detected. Its seed/preference schedule is not "
                "silently mixed with the C++ Wen-L implementation. Use a new --session-name "
                "or rerun with --reset-preference; reset preserves passenger parameters and "
                "the already consumed seed/experiment indices and backs up the old state.");
        }

        const auto stored_schema_version = integer_or(existing, "schema_version", 0);
        if (!reset && cpp_state && stored_schema_version < kStateSchemaVersion) {
            throw std::runtime_error(
                "This session predates the current mean-emotion preference schema. Use a new "
                "--session-name or --reset-preference so historical preference labels are not "
                "mixed with the current instantaneous-emotion mapping.");
        }

        if (!reset && cpp_state) {
            bool contains_legacy_non_emotion_label = false;
            if (auto comparisons_it = existing.find("sampled_comparisons");
                comparisons_it != existing.end() && comparisons_it->value().is_array()) {
                for (const auto& comparison_value : comparisons_it->value().as_array()) {
                    if (!comparison_value.is_object()) continue;
                    const std::string basis = string_or(
                        comparison_value.as_object(), "preference_basis", "");
                    if (!basis.empty() && basis != "mean emotion") {
                        contains_legacy_non_emotion_label = true;
                        break;
                    }
                }
            }
            if (contains_legacy_non_emotion_label) {
                throw std::runtime_error(
                    "This session contains preference labels from a retired aggregation rule. Use a new "
                    "--session-name or --reset-preference before continuing so historical labels "
                    "cannot contaminate the current mean-emotion learner.");
            }
        }

        const auto expected_spec = preference_feature_spec(base_config_.mpc.method);
        std::string stored_method = string_or(existing, "preference_method", "");
        std::vector<std::string> stored_names;
        if (auto names_it = existing.find("learnable_weight_names");
            names_it != existing.end()) {
            stored_names = string_array_from_json(names_it->value());
        }
        if (stored_method.empty() && stored_names == std::vector<std::string>{"speed", "sickness", "acceleration"}) {
            stored_method = "vam";
        }
        if (!reset && cpp_state && (!stored_method.empty() && stored_method != base_config_.mpc.method)) {
            throw std::runtime_error(
                "Session preference method is " + stored_method + " but this run requested " +
                base_config_.mpc.method + ". Use a different --session-name or --reset-preference.");
        }
        if (!reset && cpp_state && !stored_names.empty() && stored_names != expected_spec.names) {
            throw std::runtime_error(
                "Session learnable feature set does not match the requested method. Use a different "
                "--session-name or --reset-preference.");
        }

        const bool fixed_ttc_state = [&]() {
            auto it = existing.find("current_weights");
            if (it == existing.end() || !it->value().is_object()) return false;
            const auto& w = it->value().as_object();
            return w.contains("ttc") && !w.contains("headway") && existing.contains("fixed_ttc_weight");
        }();
        if (!reset && cpp_state && !fixed_ttc_state) {
            throw std::runtime_error(
                "This session was created with the older learnable-TTC preference model. "
                "Use a new --session-name or --reset-preference before using fixed TTC preference learning.");
        }

        if (reset) {
            const fs::path backup = state_path_.parent_path() /
                (state_path_.stem().string() + ".before_preference_reset_" +
                 timestamp_folder_name() + state_path_.extension().string());
            fs::copy_file(state_path_, backup, fs::copy_options::overwrite_existing);

            Object parameters = default_parameters();
            if (auto parameters_it = existing.find("passenger_parameters");
                parameters_it != existing.end() && parameters_it->value().is_object()) {
                parameters = parameters_it->value().as_object();
            }

            Array seed_history;
            std::int64_t next_seed_index = 0;
            std::int64_t next_experiment_index = 0;

            if (cpp_state) {
                if (auto history_it = existing.find("seed_history");
                    history_it != existing.end() && history_it->value().is_array()) {
                    seed_history = history_it->value().as_array();
                }
                next_seed_index = integer_or(existing, "next_seed_index", 0);
                next_experiment_index = infer_next_experiment_index(existing);
            } else {
                // Preserve the old Python session's deterministic seed history while
                // intentionally discarding its incompatible replay/posterior state.
                std::map<std::int64_t, std::string> path_by_seed;
                if (auto runs_it = existing.find("runs");
                    runs_it != existing.end() && runs_it->value().is_array()) {
                    for (const auto& run_value : runs_it->value().as_array()) {
                        if (!run_value.is_object()) continue;
                        const Object& run = run_value.as_object();
                        const auto seed = integer_or(run, "traffic_seed", std::numeric_limits<std::int64_t>::min());
                        const auto path = string_or(run, "experiment_path", "");
                        if (seed != std::numeric_limits<std::int64_t>::min() && !path.empty()) {
                            path_by_seed[seed] = path;
                        }
                    }
                }
                if (auto sequence_it = existing.find("traffic_seed_sequence");
                    sequence_it != existing.end() && sequence_it->value().is_object()) {
                    const Object& sequence = sequence_it->value().as_object();
                    next_seed_index = integer_or(sequence, "next_index", 0);
                    if (auto history_it = sequence.find("history");
                        history_it != sequence.end() && history_it->value().is_array()) {
                        for (const auto& legacy_value : history_it->value().as_array()) {
                            if (!legacy_value.is_object()) continue;
                            const Object& legacy = legacy_value.as_object();
                            const auto seed = integer_or(legacy, "traffic_seed", 0);
                            const auto experiment_index = integer_or(
                                legacy, "session_experiment_index",
                                static_cast<std::int64_t>(seed_history.size()));
                            Object converted{
                                {"seed", seed},
                                {"reserved_at", string_or(legacy, "reserved_at", now_iso8601())},
                                {"explicit", string_or(legacy, "source", "") != "session_default_sequence"},
                                {"advanced_default_sequence", string_or(legacy, "source", "") == "session_default_sequence"},
                                {"session_experiment_index", experiment_index},
                                {"migrated_from", "legacy Python traffic_seed_sequence"},
                            };
                            if (auto found = path_by_seed.find(seed); found != path_by_seed.end()) {
                                converted["experiment_path"] = found->second;
                            }
                            seed_history.emplace_back(std::move(converted));
                            next_experiment_index = std::max(next_experiment_index, experiment_index + 1);
                        }
                    }
                }
                if (next_experiment_index == 0) {
                    next_experiment_index = std::max<std::int64_t>(
                        next_seed_index,
                        existing.find("runs") != existing.end() && existing.at("runs").is_array()
                            ? static_cast<std::int64_t>(existing.at("runs").as_array().size())
                            : 0);
                }
            }

            Array reset_history;
            if (auto history_it = existing.find("preference_reset_history");
                history_it != existing.end() && history_it->value().is_array()) {
                reset_history = history_it->value().as_array();
            }
            reset_history.emplace_back(Object{
                {"reset_at", now_iso8601()},
                {"backup_file", backup.filename().string()},
                {"previous_core", string_or(existing, "core", "legacy Python")},
                {"previous_schema_version", integer_or(existing, "schema_version", 0)},
                {"archived_system_buffer_size",
                    existing.find("system_buffer") != existing.end() && existing.at("system_buffer").is_array()
                        ? static_cast<std::int64_t>(existing.at("system_buffer").as_array().size())
                        : existing.find("replay_buffer") != existing.end() && existing.at("replay_buffer").is_array()
                            ? static_cast<std::int64_t>(existing.at("replay_buffer").as_array().size())
                            : 0},
                {"note", "Preference weights, comparisons, and active trajectory buffer reset; passenger parameters and consumed run identities preserved."},
            });

            initialize_state(
                std::move(parameters), std::move(seed_history), next_seed_index,
                next_experiment_index, std::move(reset_history));
            if (auto created_it = existing.find("created_at");
                created_it != existing.end() && created_it->value().is_string()) {
                state_["created_at"] = created_it->value();
            }
            if (auto updates_it = existing.find("parameter_updates");
                updates_it != existing.end() && updates_it->value().is_array()) {
                state_["parameter_updates"] = updates_it->value();
            }
            if (auto cleanup_it = existing.find("cleanup_history");
                cleanup_it != existing.end() && cleanup_it->value().is_array()) {
                state_["cleanup_history"] = cleanup_it->value();
            }
        } else {
            state_ = std::move(existing);
            state_["core"] = "C++";
            state_["state_format"] = "cpp_session_v2";
            state_["preference_schedule"] = "Wen_L_boundary_informative_pairs_v1";
            const auto feature_spec = preference_feature_spec(base_config_.mpc.method);
            state_["preference_method"] = base_config_.mpc.method;
            state_["learnable_weight_names"] = string_array_json(feature_spec.names);
            if (state_.find("next_experiment_index") == state_.end()) {
                state_["next_experiment_index"] = infer_next_experiment_index(state_);
            }
        }
    }

    // Upgrade interim C++ session states that predate explicit experiment indices.
    // Existing assignments are preserved; missing entries receive the next
    // deterministic index in reservation order.
    std::int64_t inferred_next_experiment_index = 0;
    auto seed_history_it = state_.find("seed_history");
    if (seed_history_it != state_.end() && seed_history_it->value().is_array()) {
        auto& history = seed_history_it->value().as_array();
        for (auto& entry_value : history) {
            if (!entry_value.is_object()) continue;
            auto& entry = entry_value.as_object();
            auto index_it = entry.find("session_experiment_index");
            if (index_it == entry.end()) {
                entry["session_experiment_index"] = inferred_next_experiment_index;
                ++inferred_next_experiment_index;
            } else {
                inferred_next_experiment_index = std::max(
                    inferred_next_experiment_index,
                    integer_or(entry, "session_experiment_index", -1) + 1);
            }
        }
    }
    state_["next_experiment_index"] = std::max(
        integer_or(state_, "next_experiment_index", 0),
        inferred_next_experiment_index);

    Object& parameters = ensure_object(state_, "passenger_parameters");
    if (parameters.find("k1") == parameters.end()) parameters["k1"] = defaults.first;
    if (parameters.find("t1_s") == parameters.end()) parameters["t1_s"] = defaults.second;
    if (parameters.find("importance_lambda") == parameters.end()) {
        parameters["importance_lambda"] = base_config_.passenger.importance_lambda;
    }
    Array changes;
    if (k1_override) {
        changes.emplace_back(Object{{"parameter", "k1"}, {"before", number_or(parameters, "k1", defaults.first)},
                                    {"after", *k1_override}, {"source", "command-line override"},
                                    {"updated_at", now_iso8601()}});
        parameters["k1"] = *k1_override;
    }
    if (t1_override) {
        changes.emplace_back(Object{{"parameter", "t1_s"}, {"before", number_or(parameters, "t1_s", defaults.second)},
                                    {"after", *t1_override}, {"source", "command-line override"},
                                    {"updated_at", now_iso8601()}});
        parameters["t1_s"] = *t1_override;
    }
    if (!changes.empty()) {
        auto& history = ensure_array(state_, "parameter_updates");
        for (auto& change : changes) history.emplace_back(std::move(change));
    }
    state_["schema_version"] = kStateSchemaVersion;
    state_["updated_at"] = now_iso8601();
    persist();
}

void SessionManager::persist() const {
    write_json_atomic(state_path_, state_);
}

MethodWeights SessionManager::current_weights() const {
    const auto& object = require_object(state_, "current_weights");
    const double fixed_ttc_weight = base_config_.mpc.active_weights().ttc;
    const auto feature_spec = preference_feature_spec(base_config_.mpc.method);
    return grouped_normalized(MethodWeights{
        number_or(object, "speed", 0.0),
        number_or(object, "sickness", 0.0),
        number_or(object, "acceleration", 0.0),
        fixed_ttc_weight}, fixed_ttc_weight, feature_spec);
}

Config SessionManager::config_for_next_run() const {
    Config config = base_config_;
    config.passenger.name = passenger_name_;
    const auto& parameters = require_object(state_, "passenger_parameters");
    config.passenger.k1 = number_or(parameters, "k1", PassengerModel::defaults_for(passenger_name_).first);
    config.passenger.t1_s = number_or(parameters, "t1_s", PassengerModel::defaults_for(passenger_name_).second);
    config.passenger.importance_lambda = number_or(parameters, "importance_lambda", 1.0);
    if (config.preference.enabled &&
        std::find(config.preference.methods.begin(), config.preference.methods.end(), config.mpc.method) != config.preference.methods.end()) {
        config.mpc.method_weights[config.mpc.method] = current_weights();
    }
    return config;
}

int SessionManager::next_experiment_index() const {
    return static_cast<int>(integer_or(state_, "next_experiment_index", 0));
}

std::int64_t SessionManager::reserve_seed(std::optional<std::int64_t> explicit_seed,
                                          int command_offset) {
    std::int64_t seed = 0;
    bool advances_default_sequence = false;
    if (explicit_seed) {
        seed = *explicit_seed + static_cast<std::int64_t>(command_offset) * base_config_.traffic.seed_step;
    } else {
        const std::int64_t index = integer_or(state_, "next_seed_index", 0);
        seed = base_config_.traffic.seed + index * base_config_.traffic.seed_step;
        state_["next_seed_index"] = index + 1;
        advances_default_sequence = true;
    }
    const std::int64_t experiment_index = integer_or(state_, "next_experiment_index", 0);
    state_["next_experiment_index"] = experiment_index + 1;
    ensure_array(state_, "seed_history").emplace_back(Object{
        {"seed", seed}, {"reserved_at", now_iso8601()},
        {"explicit", explicit_seed.has_value()},
        {"advanced_default_sequence", advances_default_sequence},
        {"session_experiment_index", experiment_index}});
    state_["updated_at"] = now_iso8601();
    persist();
    return seed;
}

void SessionManager::associate_seed_with_experiment(
    std::int64_t seed, const fs::path& experiment_dir) {
    auto& history = ensure_array(state_, "seed_history");
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        if (!it->is_object()) continue;
        Object& entry = it->as_object();
        if (integer_or(entry, "seed", std::numeric_limits<std::int64_t>::min()) == seed &&
            entry.find("experiment_path") == entry.end()) {
            entry["experiment_path"] = experiment_dir.generic_string();
            state_["updated_at"] = now_iso8601();
            persist();
            return;
        }
    }
    throw std::runtime_error("Could not associate reserved seed with experiment folder");
}

int SessionManager::completed_trajectory_count() const {
    auto it = state_.find("system_buffer");
    return it != state_.end() && it->value().is_array()
        ? static_cast<int>(it->value().as_array().size()) : 0;
}

int SessionManager::trajectories_until_update() const {
    const int interval = base_config_.preference.update_interval_trajectories;
    const int remainder = completed_trajectory_count() % interval;
    return remainder == 0 ? interval : interval - remainder;
}

int SessionManager::update_events_completed() const {
    return static_cast<int>(integer_or(state_, "update_events_completed", 0));
}

std::vector<TrajectoryStatistics> SessionManager::system_buffer() const {
    std::vector<TrajectoryStatistics> output;
    auto it = state_.find("system_buffer");
    if (it == state_.end() || !it->value().is_array()) return output;
    for (const auto& value : it->value().as_array()) {
        if (value.is_object()) output.push_back(statistics_from_json(value.as_object()));
    }
    return output;
}

std::vector<std::vector<double>> SessionManager::query_weight_samples(int event_index) const {
    const auto feature_spec = preference_feature_spec(base_config_.mpc.method);
    const std::size_t dimension = feature_spec.indices.size();
    std::vector<std::vector<double>> output;
    auto it = state_.find("query_weight_samples");
    if (it != state_.end() && it->value().is_array()) {
        for (const auto& value : it->value().as_array()) {
            if (value.is_array() && value.as_array().size() == dimension) {
                output.push_back(vector_from_json(value, dimension));
            }
        }
        if (!output.empty()) return output;
    }
    std::mt19937_64 rng(static_cast<std::uint64_t>(base_config_.preference.replay_seed + 7919LL * event_index));
    std::normal_distribution<double> normal(base_config_.preference.prior_mean, base_config_.preference.prior_std);
    output.reserve(base_config_.preference.informative_weight_samples);
    for (int i = 0; i < base_config_.preference.informative_weight_samples; ++i) {
        std::vector<double> latent(dimension, 0.0);
        for (double& component : latent) component = normal(rng);
        output.push_back(softmax(latent));
    }
    return output;
}

PreferenceOutcome SessionManager::commit_trajectory(const RunResult& result,
                                                      const fs::path& experiment_dir,
                                                      bool eligible_for_learning) {
    PreferenceOutcome outcome;
    const auto feature_spec = preference_feature_spec(result.config.mpc.method);
    outcome.enabled = base_config_.preference.enabled &&
        std::find(base_config_.preference.methods.begin(), base_config_.preference.methods.end(), result.config.mpc.method) != base_config_.preference.methods.end();
    outcome.weights_before = current_weights();
    outcome.weights_after = outcome.weights_before;
    Object payload{
        {"schema_version", kStateSchemaVersion}, {"comparison_unit", "whole_trajectory"},
        {"sampling_policy", "Wen Eq. 17 expected posterior-volume removal"},
        {"passenger_name", passenger_name_}, {"session_name", session_name_},
        {"preference_method", result.config.mpc.method},
        {"enabled", outcome.enabled}, {"eligible_for_learning", eligible_for_learning},
        {"applied", false}, {"update_boundary", false},
        {"weights_before", weights_object(outcome.weights_before)},
        {"weights_after", weights_object(outcome.weights_after)},
        {"learnable_weights_before", learnable_weights_object(outcome.weights_before, feature_spec)},
        {"learnable_weights_after", learnable_weights_object(outcome.weights_after, feature_spec)},
        {"fixed_ttc_weight", base_config_.mpc.active_weights().ttc},
        {"learnable_weight_names", string_array_json(feature_spec.names)},
        {"update_interval_trajectories", base_config_.preference.update_interval_trajectories},
    };

    const TrajectoryStatistics stats = statistics_for(result, experiment_dir);
    payload["trajectory"] = statistics_json(stats);

    if (!eligible_for_learning || !outcome.enabled) {
        outcome.reason = !eligible_for_learning ? "trajectory excluded from preference learning" : "preference alignment disabled for this method";
        payload["reason"] = outcome.reason;
        ensure_array(state_, "runs").emplace_back(Object{{"trajectory_id", stats.trajectory_id}, {"experiment_path", stats.experiment_path},
                                 {"terminal_state", result.terminal_state}, {"preference_applied", false},
                                 {"recorded_at", now_iso8601()}});
        state_["updated_at"] = now_iso8601();
        persist();
        outcome.json = payload;
        return outcome;
    }

    auto& buffer = ensure_array(state_, "system_buffer");
    buffer.emplace_back(statistics_json(stats));
    outcome.system_buffer_size = static_cast<int>(buffer.size());
    payload["system_buffer_size"] = outcome.system_buffer_size;
    payload["replay_buffer_size"] = outcome.system_buffer_size;
    const int interval = base_config_.preference.update_interval_trajectories;
    if (outcome.system_buffer_size % interval != 0) {
        const int next = outcome.system_buffer_size + interval - outcome.system_buffer_size % interval;
        outcome.reason = "Wen update deferred until trajectory " + std::to_string(next) + " (L=" + std::to_string(interval) + ")";
        payload["reason"] = outcome.reason;
        ensure_array(state_, "runs").emplace_back(Object{{"trajectory_id", stats.trajectory_id}, {"experiment_path", stats.experiment_path},
                                 {"terminal_state", result.terminal_state}, {"preference_applied", false},
                                 {"recorded_at", now_iso8601()}});
        state_["updated_at"] = now_iso8601();
        persist();
        outcome.json = payload;
        return outcome;
    }

    outcome.update_boundary = true;
    payload["update_boundary"] = true;
    const int event_index = update_events_completed();
    const auto trajectories = system_buffer();
    const auto weight_samples = query_weight_samples(event_index);
    struct Candidate { double score; std::string pair_id; double p_left; int left; int right; };
    std::vector<Candidate> candidates;
    // Query only pairs that include at least one trajectory generated since the
    // previous Wen update boundary. This keeps each queried pair tied to current
    // on-policy/current-weight experience and prevents repeatedly counting the
    // same old-old comparison as fresh expert evidence at later boundaries.
    const int latest_block_start = std::max(
        0, static_cast<int>(trajectories.size()) - interval);
    for (int left = 0; left < static_cast<int>(trajectories.size()); ++left) {
        for (int right = left + 1; right < static_cast<int>(trajectories.size()); ++right) {
            if (left < latest_block_start && right < latest_block_start) continue;
            const auto delta = subtract(
                preference_features(trajectories[left].reward_features, feature_spec),
                preference_features(trajectories[right].reward_features, feature_spec));
            if (vector_norm(delta) <= base_config_.preference.feature_difference_tolerance) continue;
            double p = 0.0;
            for (const auto& weights : weight_samples) p += sigmoid_stable(dot(weights, delta));
            p /= std::max<std::size_t>(1, weight_samples.size());
            candidates.push_back(Candidate{std::min(p, 1.0 - p),
                canonical_pair_id(trajectories[left].trajectory_id, trajectories[right].trajectory_id),
                p, left, right});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        if (std::abs(a.score - b.score) > 1e-15) return a.score > b.score;
        return a.pair_id < b.pair_id;
    });
    outcome.candidate_pair_count = static_cast<int>(candidates.size());
    const int selected_count = std::min(interval, static_cast<int>(candidates.size()));
    outcome.sampled_pair_count = selected_count;
    payload["candidate_pair_count"] = outcome.candidate_pair_count;
    payload["candidate_scope"] =
        "pairs with at least one trajectory from the latest L-trajectory block";
    payload["latest_block_start_index"] = latest_block_start;
    payload["sampled_pair_count"] = outcome.sampled_pair_count;
    Array sampled_pairs;
    std::vector<std::vector<double>> new_deltas;
    for (int i = 0; i < selected_count; ++i) {
        const auto& candidate = candidates[i];
        const auto& left = trajectories[candidate.left];
        const auto& right = trajectories[candidate.right];

        const double left_preference_score = left.mean_emotion;
        const double right_preference_score = right.mean_emotion;
        const std::string preference_basis = "mean emotion";
        const double preference_difference =
            left_preference_score - right_preference_score;
        Object pair{
            {"pair_id", candidate.pair_id},
            {"left_trajectory_id", left.trajectory_id}, {"right_trajectory_id", right.trajectory_id},
            {"left_mean_emotion", left.mean_emotion}, {"right_mean_emotion", right.mean_emotion},
            {"left_min_emotion", left.min_emotion}, {"right_min_emotion", right.min_emotion},
            {"left_preference_score", left_preference_score},
            {"right_preference_score", right_preference_score},
            {"preference_basis", preference_basis},
            {"left_collision", left.collision}, {"right_collision", right.collision},
            {"left_minimum_ttc_s", std::isfinite(left.minimum_ttc_s) ? Json(left.minimum_ttc_s) : Json(nullptr)},
            {"right_minimum_ttc_s", std::isfinite(right.minimum_ttc_s) ? Json(right.minimum_ttc_s) : Json(nullptr)},
            {"left_safety_override_fraction", left.safety_override_percentage / 100.0},
            {"right_safety_override_fraction", right.safety_override_percentage / 100.0},
            {"information_score", candidate.score},
            {"model_left_preference_probability", candidate.p_left},
            {"update_event_index", event_index},
        };
        if (std::abs(preference_difference) <= base_config_.preference.emotion_tie_tolerance) {
            pair["preferred_trajectory_id"] = nullptr;
            pair["preference"] = "tie/no expert label";
            pair["delta_reward_features"] = nullptr;
        } else {
            const bool prefer_left = preference_difference > 0.0;
            const auto delta = prefer_left
                ? subtract(preference_features(left.reward_features, feature_spec),
                           preference_features(right.reward_features, feature_spec))
                : subtract(preference_features(right.reward_features, feature_spec),
                           preference_features(left.reward_features, feature_spec));
            pair["preferred_trajectory_id"] = prefer_left ? left.trajectory_id : right.trajectory_id;
            pair["preference"] = "preferred by " + preference_basis;
            pair["delta_reward_features"] = vector_json(delta);
            new_deltas.push_back(delta);
        }
        sampled_pairs.emplace_back(pair);
        ensure_array(state_, "sampled_comparisons").emplace_back(pair);
    }
    payload["sampled_pairs"] = sampled_pairs;
    outcome.new_non_tie_comparisons = static_cast<int>(new_deltas.size());
    payload["new_non_tie_comparisons"] = outcome.new_non_tie_comparisons;
    state_["update_events_completed"] = event_index + 1;

    if (new_deltas.empty()) {
        outcome.reason = "Wen update boundary reached, but all selected comparisons were emotion ties";
        payload["reason"] = outcome.reason;
        ensure_array(state_, "runs").emplace_back(Object{{"trajectory_id", stats.trajectory_id}, {"experiment_path", stats.experiment_path},
                                 {"terminal_state", result.terminal_state}, {"preference_applied", false},
                                 {"recorded_at", now_iso8601()}});
        state_["updated_at"] = now_iso8601();
        persist();
        outcome.json = payload;
        return outcome;
    }

    auto& posterior = ensure_array(state_, "posterior_comparisons");
    for (const auto& delta : new_deltas) {
        posterior.emplace_back(Object{{"delta_reward_features", vector_json(delta)},
                                      {"update_event_index", event_index}});
    }
    std::vector<std::vector<double>> all_deltas;
    for (const auto& value : posterior) {
        if (!value.is_object()) continue;
        auto it = value.as_object().find("delta_reward_features");
        if (it != value.as_object().end() && it->value().is_array() &&
            it->value().as_array().size() == feature_spec.indices.size()) {
            all_deltas.push_back(vector_from_json(it->value(), feature_spec.indices.size()));
        }
    }
    const auto learned_before = learnable_weights(outcome.weights_before, feature_spec);
    std::vector<double> initial(learned_before.size(), 0.0);
    for (std::size_t i = 0; i < learned_before.size(); ++i) {
        initial[i] = std::log(std::max(learned_before[i], 1e-12));
    }
    if (auto it = state_.find("last_latent_sample"); it != state_.end() &&
        it->value().is_array() && it->value().as_array().size() == initial.size()) {
        initial = vector_from_json(it->value(), initial.size(), initial);
    }
    const int update_index = static_cast<int>(integer_or(state_, "updates_completed", 0));
    const double fixed_ttc_weight = base_config_.mpc.active_weights().ttc;
    const PosteriorResult posterior_result = sample_posterior(
        all_deltas, base_config_.preference, initial, update_index, fixed_ttc_weight, feature_spec);
    outcome.applied = true;
    outcome.weights_after = posterior_result.mean_weights;
    outcome.mcmc_acceptance_rate = posterior_result.acceptance_rate;
    outcome.reason = "Wen boundary L=" + std::to_string(interval) + ": selected " +
        std::to_string(selected_count) + " informative pair(s) from " +
        std::to_string(candidates.size()) + " candidates";
    payload["applied"] = true;
    payload["reason"] = outcome.reason;
    payload["weights_after"] = weights_object(outcome.weights_after);
    payload["learnable_weights_after"] = learnable_weights_object(outcome.weights_after, feature_spec);
    const int posterior_count = static_cast<int>(posterior.size());
    payload["cumulative_comparison_count"] = posterior_count;
    payload["mcmc"] = Object{{"acceptance_rate", posterior_result.acceptance_rate},
                              {"retained_sample_count", posterior_result.retained_sample_count}};

    state_["current_weights"] = weights_object(outcome.weights_after);
    state_["last_latent_sample"] = vector_json(posterior_result.final_latent);
    Array query;
    for (const auto& row : posterior_result.query_samples) query.emplace_back(vector_json(row));
    state_["query_weight_samples"] = std::move(query);
    state_["updates_completed"] = update_index + 1;
    state_["comparison_count"] = posterior_count;
    ensure_array(state_, "runs").emplace_back(Object{{"trajectory_id", stats.trajectory_id}, {"experiment_path", stats.experiment_path},
                             {"terminal_state", result.terminal_state}, {"preference_applied", true},
                             {"weights_after", weights_object(outcome.weights_after)},
                             {"recorded_at", now_iso8601()}});
    state_["updated_at"] = now_iso8601();
    persist();
    outcome.json = payload;
    return outcome;
}

}  // namespace thesis_sim
