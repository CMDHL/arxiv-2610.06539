#include "thesis_sim/core.hpp"
#include "thesis_sim/passenger_rules.hpp"

#include <nlopt.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace thesis_sim {
namespace {

template <typename T>
T clamp_value(T value, T lower, T upper) {
    return std::max(lower, std::min(upper, value));
}

double wrap_angle(double angle) {
    constexpr double pi = 3.14159265358979323846;
    while (angle > pi) angle -= 2.0 * pi;
    while (angle < -pi) angle += 2.0 * pi;
    return angle;
}

template <typename T>
T json_number(const Object& object, const char* key, T fallback) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return fallback;
    const auto& value = it->value();
    if constexpr (std::is_integral_v<T>) {
        if (value.is_int64()) return static_cast<T>(value.as_int64());
        if (value.is_uint64()) return static_cast<T>(value.as_uint64());
        if (value.is_double()) return static_cast<T>(value.as_double());
    } else {
        if (value.is_double()) return static_cast<T>(value.as_double());
        if (value.is_int64()) return static_cast<T>(value.as_int64());
        if (value.is_uint64()) return static_cast<T>(value.as_uint64());
    }
    throw std::runtime_error(std::string("JSON field is not numeric: ") + key);
}

bool json_bool(const Object& object, const char* key, bool fallback) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return fallback;
    if (!it->value().is_bool()) {
        throw std::runtime_error(std::string("JSON field is not boolean: ") + key);
    }
    return it->value().as_bool();
}

std::string json_string(const Object& object, const char* key,
                        const std::string& fallback) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return fallback;
    if (!it->value().is_string()) {
        throw std::runtime_error(std::string("JSON field is not a string: ") + key);
    }
    return std::string(it->value().as_string().c_str());
}

std::optional<double> json_optional_double(const Object& object, const char* key) {
    auto it = object.find(key);
    if (it == object.end() || it->value().is_null()) return std::nullopt;
    if (it->value().is_double()) return it->value().as_double();
    if (it->value().is_int64()) return static_cast<double>(it->value().as_int64());
    if (it->value().is_uint64()) return static_cast<double>(it->value().as_uint64());
    throw std::runtime_error(std::string("JSON field is not numeric/null: ") + key);
}

Array method_list_json(const std::vector<std::string>& values) {
    Array array;
    for (const auto& value : values) array.emplace_back(value);
    return array;
}

std::string join_ints(const std::vector<int>& values) {
    std::ostringstream stream;
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index) stream << ';';
        stream << values[index];
    }
    return stream.str();
}

struct RectCorners {
    std::array<std::array<double, 2>, 4> points;
};

RectCorners rectangle_corners(double x, double y, double yaw,
                              double length, double width) {
    const double c = std::cos(yaw);
    const double s = std::sin(yaw);
    const double hl = 0.5 * length;
    const double hw = 0.5 * width;
    const std::array<std::array<double, 2>, 4> local{{
        {hl, hw}, {hl, -hw}, {-hl, -hw}, {-hl, hw}
    }};
    RectCorners result;
    for (std::size_t i = 0; i < local.size(); ++i) {
        result.points[i] = {x + c * local[i][0] - s * local[i][1],
                            y + s * local[i][0] + c * local[i][1]};
    }
    return result;
}

std::pair<double, double> projection(const RectCorners& rectangle,
                                     const std::array<double, 2>& axis) {
    double minimum = kInf;
    double maximum = -kInf;
    for (const auto& point : rectangle.points) {
        const double value = point[0] * axis[0] + point[1] * axis[1];
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
    }
    return {minimum, maximum};
}

bool rectangles_overlap(const RectCorners& a, const RectCorners& b) {
    std::array<std::array<double, 2>, 4> axes{};
    for (int rectangle_index = 0; rectangle_index < 2; ++rectangle_index) {
        const auto& rectangle = rectangle_index == 0 ? a : b;
        for (int edge_index = 0; edge_index < 2; ++edge_index) {
            const auto& p1 = rectangle.points[edge_index];
            const auto& p2 = rectangle.points[(edge_index + 1) % 4];
            const double ex = p2[0] - p1[0];
            const double ey = p2[1] - p1[1];
            const double length = std::hypot(ex, ey);
            axes[2 * rectangle_index + edge_index] = {-ey / length, ex / length};
        }
    }
    for (const auto& axis : axes) {
        const auto [amin, amax] = projection(a, axis);
        const auto [bmin, bmax] = projection(b, axis);
        if (amax < bmin || bmax < amin) return false;
    }
    return true;
}

std::pair<double, double> rectangle_road_margins(
    const VehicleState& state, const VehicleConfig& vehicle,
    double road_y_min, double road_y_max) {
    const auto corners = rectangle_corners(
        state.x_m, state.y_m, state.yaw_rad, vehicle.length_m, vehicle.width_m);
    double minimum_y = kInf;
    double maximum_y = -kInf;
    for (const auto& point : corners.points) {
        minimum_y = std::min(minimum_y, point[1]);
        maximum_y = std::max(maximum_y, point[1]);
    }
    return {minimum_y - road_y_min, road_y_max - maximum_y};
}

std::vector<int> collision_ids(const VehicleState& ego,
                               const std::vector<NPCVehicle>& npcs,
                               const Config& config) {
    std::vector<int> ids;
    const auto ego_rect = rectangle_corners(
        ego.x_m, ego.y_m, ego.yaw_rad,
        config.vehicle.length_m, config.vehicle.width_m);
    const auto lanes = config.road.lane_centers();
    for (const auto& npc : npcs) {
        const auto npc_rect = rectangle_corners(
            npc.x_m, lanes.at(static_cast<std::size_t>(npc.lane_index)), 0.0,
            npc.length_m, npc.width_m);
        if (rectangles_overlap(ego_rect, npc_rect)) ids.push_back(npc.vehicle_id);
    }
    return ids;
}

double point_segment_distance(
    const std::array<double, 2>& p,
    const std::array<double, 2>& a,
    const std::array<double, 2>& b) {
    const double dx = b[0] - a[0];
    const double dy = b[1] - a[1];
    const double denom = dx * dx + dy * dy;
    if (denom <= 1e-18) return std::hypot(p[0] - a[0], p[1] - a[1]);
    const double t = clamp_value(
        ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / denom, 0.0, 1.0);
    const double qx = a[0] + t * dx;
    const double qy = a[1] + t * dy;
    return std::hypot(p[0] - qx, p[1] - qy);
}

double rectangle_clearance(const RectCorners& a, const RectCorners& b) {
    if (rectangles_overlap(a, b)) return 0.0;
    double best = kInf;
    for (int i = 0; i < 4; ++i) {
        const auto& a0 = a.points[i];
        const auto& a1 = a.points[(i + 1) % 4];
        const auto& b0 = b.points[i];
        const auto& b1 = b.points[(i + 1) % 4];
        for (const auto& p : a.points) best = std::min(best, point_segment_distance(p, b0, b1));
        for (const auto& p : b.points) best = std::min(best, point_segment_distance(p, a0, a1));
    }
    return best;
}

std::vector<NPCVehicle> interpolate_npc_stage(
    const std::vector<NPCVehicle>& start,
    const std::vector<NPCVehicle>& end,
    double alpha,
    double dt_s) {
    // The surrounding set is tiny (<= ~18 vehicles), so linear id lookup is
    // cheaper here than constructing std::map/std::set objects at every 0.05 s
    // geometry sample.
    std::vector<NPCVehicle> result;
    result.reserve(start.size() + end.size());
    for (const auto& npc : start) {
        NPCVehicle value = npc;
        const auto it = std::find_if(end.begin(), end.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == npc.vehicle_id;
        });
        if (it != end.end()) {
            value.x_m = npc.x_m + alpha * (it->x_m - npc.x_m);
            value.speed_mps = npc.speed_mps + alpha * (it->speed_mps - npc.speed_mps);
            value.desired_speed_mps = it->desired_speed_mps;
            value.lane_index = it->lane_index;
            value.recycle_count = it->recycle_count;
        } else {
            value.x_m += alpha * npc.speed_mps * dt_s;
        }
        result.push_back(value);
    }
    // If a vehicle enters the prediction window at the end of a segment,
    // back-project it so it is not invisible during the preceding substeps.
    for (const auto& npc : end) {
        const bool already_present = std::any_of(start.begin(), start.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == npc.vehicle_id;
        });
        if (already_present) continue;
        NPCVehicle value = npc;
        value.x_m -= (1.0 - alpha) * npc.speed_mps * dt_s;
        result.push_back(value);
    }
    return result;
}


// Conservative orientation-aware safety envelope used by both planner TTC and
// runtime safety. For one 0.25 s prediction segment we rotate an ellipse with
// the segment's mid-yaw and choose its semi-axes so that it contains the full
// relative-center region in which the two physical rectangles could overlap
// for ANY interpolated ego yaw between the segment endpoints. The ellipse is
// therefore conservative: it can report risk early, but a rectangle collision
// cannot occur without entering the ellipse first under the same segment model.
// Relative-center motion over the segment is linear, so time-to-entry is one
// quadratic solve -- no 0.05 s geometry sampling is required.

constexpr double kPi = 3.14159265358979323846;

// max_{q in [lo, hi]} a |cos q| + b |sin q|. This is the projection radius
// of a rectangle (half-sizes a,b) onto a fixed axis while its yaw varies over
// a continuous interval. Evaluating endpoints plus the analytic stationary
// points makes the bound exact for the interval.
double maximum_projection_over_angle(
    double a, double b, double lo, double hi) {
    if (lo > hi) std::swap(lo, hi);
    auto value = [a, b](double q) {
        return a * std::abs(std::cos(q)) + b * std::abs(std::sin(q));
    };
    double best = std::max(value(lo), value(hi));
    const double phi = std::atan2(b, a);
    const int first_k = static_cast<int>(std::floor((lo - phi) / kPi)) - 1;
    const int last_k = static_cast<int>(std::ceil((hi + phi) / kPi)) + 1;
    for (int k = first_k; k <= last_k; ++k) {
        for (double q : {phi + k * kPi, -phi + k * kPi}) {
            if (lo <= q && q <= hi) best = std::max(best, value(q));
        }
    }
    return best;
}

struct EnvelopeVector2 {
    double x{0.0};
    double y{0.0};
};

struct ConservativeEllipseEnvelope {
    double yaw_rad{0.0};
    double semi_longitudinal_m{0.0};
    double semi_lateral_m{0.0};
};

ConservativeEllipseEnvelope conservative_pairwise_ellipse(
    double start_ego_yaw,
    double end_ego_yaw,
    double ego_length_m,
    double ego_width_m,
    double npc_length_m,
    double npc_width_m) {
    const double yaw_delta = wrap_angle(end_ego_yaw - start_ego_yaw);
    const double envelope_yaw = wrap_angle(start_ego_yaw + 0.5 * yaw_delta);
    const double half_delta = 0.5 * std::abs(yaw_delta);

    const double ego_half_length = 0.5 * ego_length_m;
    const double ego_half_width = 0.5 * ego_width_m;
    const double npc_half_length = 0.5 * npc_length_m;
    const double npc_half_width = 0.5 * npc_width_m;

    // In the envelope frame the ego yaw varies only over [-half_delta,+half_delta].
    const double ego_longitudinal_radius = maximum_projection_over_angle(
        ego_half_length, ego_half_width, -half_delta, half_delta);
    const double ego_lateral_radius = maximum_projection_over_angle(
        ego_half_width, ego_half_length, -half_delta, half_delta);

    // NPCs are road-aligned (yaw 0) in this simulator.
    const double npc_relative_yaw = -envelope_yaw;
    const double npc_longitudinal_radius =
        npc_half_length * std::abs(std::cos(npc_relative_yaw)) +
        npc_half_width * std::abs(std::sin(npc_relative_yaw));
    const double npc_lateral_radius =
        npc_half_length * std::abs(std::sin(npc_relative_yaw)) +
        npc_half_width * std::abs(std::cos(npc_relative_yaw));

    // The Minkowski collision region lies inside the rectangle with these
    // half-extents. The minimum-area axis-aligned ellipse that contains that
    // rectangle has semi-axes sqrt(2)*hx and sqrt(2)*hy.
    constexpr double sqrt_two = 1.4142135623730950488;
    return ConservativeEllipseEnvelope{
        envelope_yaw,
        sqrt_two * (ego_longitudinal_radius + npc_longitudinal_radius),
        sqrt_two * (ego_lateral_radius + npc_lateral_radius)};
}

struct NpcSegmentEndpoints {
    NPCVehicle start;
    NPCVehicle end;
};

std::vector<NpcSegmentEndpoints> npc_segment_endpoints(
    const std::vector<NPCVehicle>& start,
    const std::vector<NPCVehicle>& end,
    double dt_s) {
    std::vector<NpcSegmentEndpoints> pairs;
    pairs.reserve(start.size() + end.size());
    for (const auto& start_npc : start) {
        NPCVehicle end_npc = start_npc;
        const auto it = std::find_if(end.begin(), end.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == start_npc.vehicle_id;
        });
        if (it != end.end()) {
            end_npc = *it;
        } else {
            end_npc.x_m += end_npc.speed_mps * dt_s;
        }
        pairs.push_back(NpcSegmentEndpoints{start_npc, end_npc});
    }
    for (const auto& end_npc : end) {
        const bool existed = std::any_of(start.begin(), start.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == end_npc.vehicle_id;
        });
        if (existed) continue;
        NPCVehicle start_npc = end_npc;
        start_npc.x_m -= start_npc.speed_mps * dt_s;
        pairs.push_back(NpcSegmentEndpoints{start_npc, end_npc});
    }
    return pairs;
}

// TTC from the beginning of one prediction segment to entry into its
// conservative rotated ellipse. The same ellipse also encloses every physical
// rectangle-overlap configuration during the segment's yaw interval.
double conservative_segment_ellipse_ttc(
    const VehicleState& start_ego,
    const VehicleState& end_ego,
    const NPCVehicle& start_npc,
    const NPCVehicle& end_npc,
    double start_npc_y,
    double end_npc_y,
    double dt_s,
    const VehicleConfig& vehicle) {
    const auto envelope = conservative_pairwise_ellipse(
        start_ego.yaw_rad, end_ego.yaw_rad,
        vehicle.length_m, vehicle.width_m,
        start_npc.length_m, start_npc.width_m);
    const double c = std::cos(envelope.yaw_rad);
    const double s = std::sin(envelope.yaw_rad);
    auto rotate_into_envelope = [c, s](double x, double y) {
        return EnvelopeVector2{x * c + y * s, -x * s + y * c};
    };

    const EnvelopeVector2 relative_start = rotate_into_envelope(
        start_npc.x_m - start_ego.x_m,
        start_npc_y - start_ego.y_m);
    const EnvelopeVector2 relative_end = rotate_into_envelope(
        end_npc.x_m - end_ego.x_m,
        end_npc_y - end_ego.y_m);
    const EnvelopeVector2 relative_velocity{
        (relative_end.x - relative_start.x) / dt_s,
        (relative_end.y - relative_start.y) / dt_s};

    const double a2 = envelope.semi_longitudinal_m * envelope.semi_longitudinal_m;
    const double b2 = envelope.semi_lateral_m * envelope.semi_lateral_m;
    const double c0 =
        relative_start.x * relative_start.x / a2 +
        relative_start.y * relative_start.y / b2 - 1.0;
    if (c0 <= 0.0) return 0.0;

    const double qa =
        relative_velocity.x * relative_velocity.x / a2 +
        relative_velocity.y * relative_velocity.y / b2;
    if (qa <= 1e-18) return kInf;
    const double qb = 2.0 * (
        relative_start.x * relative_velocity.x / a2 +
        relative_start.y * relative_velocity.y / b2);
    const double discriminant = qb * qb - 4.0 * qa * c0;
    if (discriminant < 0.0) return kInf;
    const double root = std::sqrt(std::max(0.0, discriminant));
    const double t1 = (-qb - root) / (2.0 * qa);
    const double t2 = (-qb + root) / (2.0 * qa);
    if (t2 < 0.0) return kInf;
    return t1 >= 0.0 ? t1 : t2;
}



double conservative_segment_minimum_ttc(
    const VehicleState& start_ego,
    const VehicleState& end_ego,
    const std::vector<NPCVehicle>& start_npcs,
    const std::vector<NPCVehicle>& end_npcs,
    double dt_s,
    const Config& config) {
    double best = kInf;
    const auto lane_centers = config.road.lane_centers();

    // Hot-path version for NLopt: no temporary pair vector and no road checks.
    for (const auto& start_npc : start_npcs) {
        if (start_npc.lane_index < 0 || start_npc.lane_index >= config.road.lane_count) continue;
        NPCVehicle end_npc = start_npc;
        const auto it = std::find_if(end_npcs.begin(), end_npcs.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == start_npc.vehicle_id;
        });
        if (it != end_npcs.end()) end_npc = *it;
        else end_npc.x_m += end_npc.speed_mps * dt_s;
        if (end_npc.lane_index < 0 || end_npc.lane_index >= config.road.lane_count) continue;
        const double ttc = conservative_segment_ellipse_ttc(
            start_ego, end_ego, start_npc, end_npc,
            lane_centers.at(static_cast<std::size_t>(start_npc.lane_index)),
            lane_centers.at(static_cast<std::size_t>(end_npc.lane_index)),
            dt_s, config.vehicle);
        best = std::min(best, ttc);
        if (best <= 0.0) return 0.0;
    }
    for (const auto& end_npc : end_npcs) {
        const bool existed = std::any_of(start_npcs.begin(), start_npcs.end(), [&](const NPCVehicle& candidate) {
            return candidate.vehicle_id == end_npc.vehicle_id;
        });
        if (existed || end_npc.lane_index < 0 || end_npc.lane_index >= config.road.lane_count) continue;
        NPCVehicle start_npc = end_npc;
        start_npc.x_m -= start_npc.speed_mps * dt_s;
        const double ttc = conservative_segment_ellipse_ttc(
            start_ego, end_ego, start_npc, end_npc,
            lane_centers.at(static_cast<std::size_t>(start_npc.lane_index)),
            lane_centers.at(static_cast<std::size_t>(end_npc.lane_index)),
            dt_s, config.vehicle);
        best = std::min(best, ttc);
        if (best <= 0.0) return 0.0;
    }
    return best;
}

struct ConservativeSegmentRisk {
    double minimum_ttc_s{kInf};
    double minimum_road_margin_m{kInf};
    std::vector<int> envelope_conflict_npc_ids;
};

ConservativeSegmentRisk conservative_segment_risk(
    const VehicleState& start_ego,
    const VehicleState& end_ego,
    const std::vector<NPCVehicle>& start_npcs,
    const std::vector<NPCVehicle>& end_npcs,
    double dt_s,
    const Config& config) {
    ConservativeSegmentRisk risk;
    const auto lane_centers = config.road.lane_centers();

    // Continuous road-boundary guarantee for the same interpolated segment:
    // center y is linear, while the exact maximum vertical rectangle radius
    // over the yaw interval is computed analytically.
    const double yaw_delta = wrap_angle(end_ego.yaw_rad - start_ego.yaw_rad);
    const double yaw_lo = start_ego.yaw_rad + std::min(0.0, yaw_delta);
    const double yaw_hi = start_ego.yaw_rad + std::max(0.0, yaw_delta);
    const double max_vertical_radius = maximum_projection_over_angle(
        0.5 * config.vehicle.length_m,
        0.5 * config.vehicle.width_m,
        yaw_lo - 0.5 * kPi,
        yaw_hi - 0.5 * kPi);
    const double minimum_center_y = std::min(start_ego.y_m, end_ego.y_m);
    const double maximum_center_y = std::max(start_ego.y_m, end_ego.y_m);
    const double physical_road_margin = std::min(
        minimum_center_y - max_vertical_radius - config.road.y_min(),
        config.road.y_max() - (maximum_center_y + max_vertical_radius));
    const double planner_center_margin = std::min(
        minimum_center_y - config.road.effective_ego_center_y_min(config.vehicle.width_m),
        config.road.effective_ego_center_y_max(config.vehicle.width_m) - maximum_center_y);
    // Safety candidates must remain inside the same ego-center lateral bounds
    // enforced by the normal MPC, in addition to keeping the physical vehicle
    // rectangle inside the road.  Otherwise the override can leave the ego in
    // a state from which the next normal MPC problem is infeasible.
    risk.minimum_road_margin_m = std::min(physical_road_margin, planner_center_margin);

    for (const auto& pair : npc_segment_endpoints(start_npcs, end_npcs, dt_s)) {
        if (pair.start.lane_index < 0 || pair.start.lane_index >= config.road.lane_count ||
            pair.end.lane_index < 0 || pair.end.lane_index >= config.road.lane_count) {
            continue;
        }
        const double start_y = lane_centers.at(static_cast<std::size_t>(pair.start.lane_index));
        const double end_y = lane_centers.at(static_cast<std::size_t>(pair.end.lane_index));
        const double ttc = conservative_segment_ellipse_ttc(
            start_ego, end_ego, pair.start, pair.end,
            start_y, end_y, dt_s, config.vehicle);
        risk.minimum_ttc_s = std::min(risk.minimum_ttc_s, ttc);
        if (ttc <= dt_s + 1e-12) {
            risk.envelope_conflict_npc_ids.push_back(pair.start.vehicle_id);
        }
    }
    return risk;
}


std::vector<NPCVehicle> prediction_at_time(
    const std::vector<NPCVehicle>& current_npcs,
    const std::vector<std::vector<NPCVehicle>>& predictions,
    double t_s,
    double stage_dt_s) {
    if (predictions.empty() || t_s <= 0.0) return current_npcs;
    const double stage_position = t_s / stage_dt_s;
    const int end_stage = std::max(0, static_cast<int>(std::ceil(stage_position - 1e-12)) - 1);
    if (end_stage >= static_cast<int>(predictions.size())) {
        std::vector<NPCVehicle> projected = predictions.back();
        const double extra = t_s - static_cast<double>(predictions.size()) * stage_dt_s;
        for (auto& npc : projected) npc.x_m += npc.speed_mps * std::max(0.0, extra);
        return projected;
    }
    const double segment_start_t = end_stage * stage_dt_s;
    const double alpha = clamp_value(
        (t_s - segment_start_t) / stage_dt_s, 0.0, 1.0);
    const auto& start = end_stage == 0 ? current_npcs : predictions[static_cast<std::size_t>(end_stage - 1)];
    const auto& end = predictions[static_cast<std::size_t>(end_stage)];
    return interpolate_npc_stage(start, end, alpha, stage_dt_s);
}

}  // namespace

Vec3& Vec3::operator+=(const Vec3& other) { x += other.x; y += other.y; z += other.z; return *this; }
Vec3& Vec3::operator-=(const Vec3& other) { x -= other.x; y -= other.y; z -= other.z; return *this; }
Vec3& Vec3::operator*=(double scalar) { x *= scalar; y *= scalar; z *= scalar; return *this; }
Vec3 operator+(Vec3 a, const Vec3& b) { return a += b; }
Vec3 operator-(Vec3 a, const Vec3& b) { return a -= b; }
Vec3 operator*(Vec3 a, double scalar) { return a *= scalar; }
Vec3 operator*(double scalar, Vec3 a) { return a *= scalar; }
Vec3 operator/(Vec3 a, double scalar) { return a *= (1.0 / scalar); }
double norm(const Vec3& value) { return std::sqrt(value.x * value.x + value.y * value.y + value.z * value.z); }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3{a.y * b.z - a.z * b.y,
                a.z * b.x - a.x * b.z,
                a.x * b.y - a.y * b.x};
}

std::vector<double> RoadConfig::lane_centers() const {
    std::vector<double> centers;
    centers.reserve(static_cast<std::size_t>(lane_count));
    const double start = -0.5 * (lane_count - 1) * lane_width_m;
    for (int lane = 0; lane < lane_count; ++lane) centers.push_back(start + lane * lane_width_m);
    return centers;
}
double RoadConfig::y_min() const { return lane_centers().front() - 0.5 * lane_width_m; }
double RoadConfig::y_max() const { return lane_centers().back() + 0.5 * lane_width_m; }
double RoadConfig::effective_ego_center_y_min(double vehicle_width_m) const {
    return ego_center_y_min_m.value_or(y_min() + 0.5 * vehicle_width_m);
}
double RoadConfig::effective_ego_center_y_max(double vehicle_width_m) const {
    return ego_center_y_max_m.value_or(y_max() - 0.5 * vehicle_width_m);
}

MethodWeights MPCConfig::active_weights() const {
    auto it = method_weights.find(method);
    if (it == method_weights.end()) throw std::runtime_error("Unknown MPC method: " + method);
    return it->second;
}

void Config::validate() const {
    if (road.lane_count != 3) throw std::runtime_error("Exactly three lanes are required");
    if (std::abs(mpc.dt_s - simulation.dt_s) > 1e-12) throw std::runtime_error("MPC and simulation dt must match");
    if (vehicle.speed_max_mps <= 0.0) throw std::runtime_error("speed_max_mps must be positive");
    if (vehicle.accel_min_mps2 >= 0.0 || vehicle.accel_max_mps2 <= 0.0) throw std::runtime_error("Invalid acceleration bounds");
    if (traffic.npc_count < 0) throw std::runtime_error("npc_count must be nonnegative");
    if (traffic.seed_step < 0) throw std::runtime_error("seed_step must be nonnegative");
    if (preference.update_interval_trajectories < 2) throw std::runtime_error("Preference interval L must be at least 2");
    if (mpc.headway_max_distance_m <= 0.0)
        throw std::runtime_error("Headway maximum distance must be positive");
    if (mpc.ttc_cost_threshold_s <= 0.0)
        throw std::runtime_error("TTC cost threshold must be positive");
    if (safety.override_horizon_s < simulation.dt_s)
        throw std::runtime_error("Safety override horizon must be at least one simulation step");
    if (simulation.duration_s && *simulation.duration_s <= 0.0) throw std::runtime_error("duration must be positive");
}

Config load_config(const fs::path& path) {
    const auto root_value = read_json(path);
    if (!root_value.is_object()) throw std::runtime_error("Config root must be an object");
    const auto& root = root_value.as_object();
    Config config;

    if (auto it = root.find("road"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.road.lane_count = json_number(o, "lane_count", config.road.lane_count);
        config.road.lane_width_m = json_number(o, "lane_width_m", config.road.lane_width_m);
        config.road.road_length_m = json_number(o, "road_length_m", config.road.road_length_m);
        config.road.ego_center_y_min_m = json_optional_double(o, "ego_center_y_min_m");
        config.road.ego_center_y_max_m = json_optional_double(o, "ego_center_y_max_m");
    }
    if (auto it = root.find("vehicle"); it != root.end()) {
        const auto& o = it->value().as_object();
#define LOAD_VEH(field) config.vehicle.field = json_number(o, #field, config.vehicle.field)
        LOAD_VEH(wheelbase_m); LOAD_VEH(rear_axle_to_cg_m); LOAD_VEH(length_m); LOAD_VEH(width_m);
        LOAD_VEH(speed_min_mps); LOAD_VEH(speed_max_mps); LOAD_VEH(accel_min_mps2); LOAD_VEH(accel_max_mps2);
        LOAD_VEH(lateral_accel_max_mps2); LOAD_VEH(steering_max_rad); LOAD_VEH(steering_rate_max_radps);
#undef LOAD_VEH
    }
    if (auto it = root.find("traffic"); it != root.end()) {
        const auto& o = it->value().as_object();
#define LOAD_TRAFFIC(field) config.traffic.field = json_number(o, #field, config.traffic.field)
        LOAD_TRAFFIC(seed); LOAD_TRAFFIC(seed_step); LOAD_TRAFFIC(npc_count);
        LOAD_TRAFFIC(desired_speed_min_mps); LOAD_TRAFFIC(desired_speed_max_mps);
        LOAD_TRAFFIC(idm_time_headway_s); LOAD_TRAFFIC(idm_min_gap_m); LOAD_TRAFFIC(idm_max_accel_mps2);
        LOAD_TRAFFIC(idm_comfort_brake_mps2); LOAD_TRAFFIC(idm_delta); LOAD_TRAFFIC(population_behind_m);
        LOAD_TRAFFIC(population_ahead_m); LOAD_TRAFFIC(placement_jitter_fraction);
        LOAD_TRAFFIC(surrounding_forward_m); LOAD_TRAFFIC(surrounding_rear_m);
#undef LOAD_TRAFFIC
    }
    if (auto it = root.find("svc"); it != root.end()) {
        const auto& o = it->value().as_object();
#define LOAD_SVC(field) config.svc.field = json_number(o, #field, config.svc.field)
        LOAD_SVC(tau_vertical_s); LOAD_SVC(tau_scc_s); LOAD_SVC(k_a); LOAD_SVC(k_omega);
        LOAD_SVC(k_ac); LOAD_SVC(k_vc); LOAD_SVC(k_omega_c); LOAD_SVC(k_g_vis);
        LOAD_SVC(k_omega_vis); LOAD_SVC(gravity_mps2); LOAD_SVC(integration_substep_s);
#undef LOAD_SVC
    }
    if (auto it = root.find("passenger"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.passenger.name = json_string(o, "name", config.passenger.name);
        config.passenger.importance_lambda = json_number(o, "importance_lambda", config.passenger.importance_lambda);
        config.passenger.k1 = json_optional_double(o, "k1");
        config.passenger.t1_s = json_optional_double(o, "t1_s");
    }
    config.mpc.method_weights = {
        {"v", MethodWeights{1.0, 0.0, 0.0, 0.0}},
        {"va", MethodWeights{0.25, 0.0, 0.25, 0.5}},
        {"vm", MethodWeights{0.25, 0.25, 0.0, 0.5}},
        {"vam", MethodWeights{1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5}},
    };
    if (auto it = root.find("mpc"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.mpc.method = json_string(o, "method", config.mpc.method);
#define LOAD_MPC(field) config.mpc.field = json_number(o, #field, config.mpc.field)
        LOAD_MPC(dt_s); LOAD_MPC(horizon_steps);
        LOAD_MPC(headway_max_distance_m); LOAD_MPC(ttc_cost_threshold_s);
        LOAD_MPC(max_abs_yaw_rad); LOAD_MPC(feasibility_tolerance); LOAD_MPC(control_blocks);
        LOAD_MPC(max_solver_evaluations); LOAD_MPC(solver_ftol);
        LOAD_MPC(solver_fd_step); LOAD_MPC(solver_constraint_tolerance);
        // Backward compatibility with configs from the preliminary pattern-search build.
        config.mpc.max_solver_evaluations = json_number(
            o, "max_solver_iterations", config.mpc.max_solver_evaluations);
#undef LOAD_MPC
        if (auto weights_it = o.find("method_weights"); weights_it != o.end()) {
            const auto& weights_object = weights_it->value().as_object();
            for (const auto& method : {"v", "va", "vm", "vam"}) {
                if (auto method_it = weights_object.find(method); method_it != weights_object.end()) {
                    const auto& w = method_it->value().as_object();
                    config.mpc.method_weights[method] = MethodWeights{
                        json_number(w, "w_speed", config.mpc.method_weights[method].speed),
                        json_number(w, "w_sickness", config.mpc.method_weights[method].sickness),
                        json_number(w, "w_acceleration", config.mpc.method_weights[method].acceleration),
                        json_number(w, "w_ttc", config.mpc.method_weights[method].ttc),
                    };
                }
            }
        }
    }
    if (auto it = root.find("safety_override"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.safety.enabled = json_bool(o, "enabled", config.safety.enabled);
#define LOAD_SAFE(field) config.safety.field = json_number(o, #field, config.safety.field)
        LOAD_SAFE(trigger_ttc_s); LOAD_SAFE(time_headway_s);
        LOAD_SAFE(min_gap_m); LOAD_SAFE(idm_accel_mps2); LOAD_SAFE(comfort_brake_mps2);
        LOAD_SAFE(lateral_buffer_m); LOAD_SAFE(road_margin_m); LOAD_SAFE(lookahead_time_s);
        LOAD_SAFE(min_lookahead_m); LOAD_SAFE(override_horizon_s);
#undef LOAD_SAFE
    }
    if (auto it = root.find("simulation"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.simulation.duration_s = json_optional_double(o, "duration_s");
        config.simulation.dt_s = json_number(o, "dt_s", config.simulation.dt_s);
        config.simulation.ego_initial_x_m = json_number(o, "ego_initial_x_m", config.simulation.ego_initial_x_m);
        config.simulation.ego_initial_lane = json_number(o, "ego_initial_lane", config.simulation.ego_initial_lane);
        config.simulation.ego_initial_speed_mps = json_number(o, "ego_initial_speed_mps", config.simulation.ego_initial_speed_mps);
        config.simulation.experiment_root = json_string(o, "experiment_root", config.simulation.experiment_root.string());
        config.simulation.status_update_period_frames = json_number(o, "status_update_period_frames", config.simulation.status_update_period_frames);
    }
    if (auto it = root.find("preference_alignment"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.preference.enabled = json_bool(o, "enabled", config.preference.enabled);
        if (auto methods = o.find("methods"); methods != o.end() && methods->value().is_array()) {
            config.preference.methods.clear();
            for (const auto& value : methods->value().as_array()) config.preference.methods.emplace_back(value.as_string().c_str());
        }
        // Load the new Wen interval, while accepting the previous first-update
        // threshold as a migration source.
        if (o.contains("update_interval_trajectories")) {
            config.preference.update_interval_trajectories = json_number(o, "update_interval_trajectories", config.preference.update_interval_trajectories);
        } else if (o.contains("replay_buffer_min_size")) {
            config.preference.update_interval_trajectories = json_number(o, "replay_buffer_min_size", config.preference.update_interval_trajectories);
        }
#define LOAD_PREF(field) config.preference.field = json_number(o, #field, config.preference.field)
        LOAD_PREF(informative_weight_samples); LOAD_PREF(emotion_tie_tolerance);
        LOAD_PREF(feature_difference_tolerance); LOAD_PREF(prior_mean); LOAD_PREF(prior_std);
        LOAD_PREF(mcmc_chains); LOAD_PREF(mcmc_burn_in); LOAD_PREF(mcmc_samples);
        LOAD_PREF(mcmc_thin); LOAD_PREF(proposal_std); LOAD_PREF(replay_seed);
#undef LOAD_PREF
        config.preference.session_state_filename = json_string(o, "session_state_filename", config.preference.session_state_filename);
    }
    if (auto it = root.find("evaluation"); it != root.end()) {
        const auto& o = it->value().as_object();
        config.evaluation.enabled = json_bool(o, "enabled", config.evaluation.enabled);
        config.evaluation.runs_after_update = json_number(o, "runs_after_update", config.evaluation.runs_after_update);
        config.evaluation.seed = json_number(o, "seed", config.evaluation.seed);
        config.evaluation.seed_step = json_number(o, "seed_step", config.evaluation.seed_step);
    }
    config.validate();
    return config;
}

Json config_to_json(const Config& c) {
    Object method_weights;
    for (const auto& [method, weights] : c.mpc.method_weights) {
        method_weights[method] = Object{{"w_speed", weights.speed},
                                        {"w_sickness", weights.sickness},
                                        {"w_acceleration", weights.acceleration},
                                        {"w_ttc", weights.ttc}};
    }
    Object root;
    root["road"] = Object{{"lane_count", c.road.lane_count}, {"lane_width_m", c.road.lane_width_m},
                           {"road_length_m", c.road.road_length_m},
                           {"ego_center_y_min_m", c.road.ego_center_y_min_m ? Json(*c.road.ego_center_y_min_m) : Json(nullptr)},
                           {"ego_center_y_max_m", c.road.ego_center_y_max_m ? Json(*c.road.ego_center_y_max_m) : Json(nullptr)}};
    root["vehicle"] = Object{{"wheelbase_m", c.vehicle.wheelbase_m}, {"rear_axle_to_cg_m", c.vehicle.rear_axle_to_cg_m},
                              {"length_m", c.vehicle.length_m}, {"width_m", c.vehicle.width_m},
                              {"speed_min_mps", c.vehicle.speed_min_mps}, {"speed_max_mps", c.vehicle.speed_max_mps},
                              {"accel_min_mps2", c.vehicle.accel_min_mps2}, {"accel_max_mps2", c.vehicle.accel_max_mps2},
                              {"lateral_accel_max_mps2", c.vehicle.lateral_accel_max_mps2},
                              {"steering_max_rad", c.vehicle.steering_max_rad},
                              {"steering_rate_max_radps", c.vehicle.steering_rate_max_radps}};
    root["traffic"] = Object{{"seed", c.traffic.seed}, {"seed_step", c.traffic.seed_step}, {"npc_count", c.traffic.npc_count},
                              {"desired_speed_min_mps", c.traffic.desired_speed_min_mps},
                              {"desired_speed_max_mps", c.traffic.desired_speed_max_mps},
                              {"idm_time_headway_s", c.traffic.idm_time_headway_s}, {"idm_min_gap_m", c.traffic.idm_min_gap_m},
                              {"idm_max_accel_mps2", c.traffic.idm_max_accel_mps2},
                              {"idm_comfort_brake_mps2", c.traffic.idm_comfort_brake_mps2},
                              {"idm_delta", c.traffic.idm_delta}, {"population_behind_m", c.traffic.population_behind_m},
                              {"population_ahead_m", c.traffic.population_ahead_m},
                              {"placement_jitter_fraction", c.traffic.placement_jitter_fraction},
                              {"surrounding_forward_m", c.traffic.surrounding_forward_m},
                              {"surrounding_rear_m", c.traffic.surrounding_rear_m}};
    root["svc"] = Object{{"tau_vertical_s", c.svc.tau_vertical_s}, {"tau_scc_s", c.svc.tau_scc_s},
                          {"k_a", c.svc.k_a}, {"k_omega", c.svc.k_omega}, {"k_ac", c.svc.k_ac},
                          {"k_vc", c.svc.k_vc}, {"k_omega_c", c.svc.k_omega_c}, {"k_g_vis", c.svc.k_g_vis},
                          {"k_omega_vis", c.svc.k_omega_vis}, {"gravity_mps2", c.svc.gravity_mps2},
                          {"integration_substep_s", c.svc.integration_substep_s}};
    root["passenger"] = Object{{"name", c.passenger.name}, {"importance_lambda", c.passenger.importance_lambda},
                                {"k1", c.passenger.k1 ? Json(*c.passenger.k1) : Json(nullptr)},
                                {"t1_s", c.passenger.t1_s ? Json(*c.passenger.t1_s) : Json(nullptr)}};
    root["mpc"] = Object{{"method", c.mpc.method}, {"dt_s", c.mpc.dt_s}, {"horizon_steps", c.mpc.horizon_steps},
                          {"method_weights", std::move(method_weights)},
                          {"headway_max_distance_m", c.mpc.headway_max_distance_m},
                          {"ttc_cost_threshold_s", c.mpc.ttc_cost_threshold_s},
                          {"max_abs_yaw_rad", c.mpc.max_abs_yaw_rad},
                          {"feasibility_tolerance", c.mpc.feasibility_tolerance}, {"control_blocks", c.mpc.control_blocks},
                          {"max_solver_evaluations", c.mpc.max_solver_evaluations}, {"solver_ftol", c.mpc.solver_ftol},
                          {"solver_fd_step", c.mpc.solver_fd_step},
                          {"solver_constraint_tolerance", c.mpc.solver_constraint_tolerance}};
    root["safety_override"] = Object{{"enabled", c.safety.enabled}, {"trigger_ttc_s", c.safety.trigger_ttc_s},
                                      {"time_headway_s", c.safety.time_headway_s},
                                      {"min_gap_m", c.safety.min_gap_m}, {"idm_accel_mps2", c.safety.idm_accel_mps2},
                                      {"comfort_brake_mps2", c.safety.comfort_brake_mps2},
                                      {"lateral_buffer_m", c.safety.lateral_buffer_m}, {"road_margin_m", c.safety.road_margin_m},
                                      {"lookahead_time_s", c.safety.lookahead_time_s}, {"min_lookahead_m", c.safety.min_lookahead_m},
                                      {"override_horizon_s", c.safety.override_horizon_s}};
    root["simulation"] = Object{{"duration_s", c.simulation.duration_s ? Json(*c.simulation.duration_s) : Json(nullptr)},
                                 {"dt_s", c.simulation.dt_s}, {"ego_initial_x_m", c.simulation.ego_initial_x_m},
                                 {"ego_initial_lane", c.simulation.ego_initial_lane},
                                 {"ego_initial_speed_mps", c.simulation.ego_initial_speed_mps},
                                 {"experiment_root", c.simulation.experiment_root.string()},
                                 {"status_update_period_frames", c.simulation.status_update_period_frames}};
    root["preference_alignment"] = Object{{"enabled", c.preference.enabled}, {"methods", method_list_json(c.preference.methods)},
                                           {"update_interval_trajectories", c.preference.update_interval_trajectories},
                                           {"informative_weight_samples", c.preference.informative_weight_samples},
                                           {"emotion_tie_tolerance", c.preference.emotion_tie_tolerance},
                                           {"feature_difference_tolerance", c.preference.feature_difference_tolerance},
                                           {"prior_mean", c.preference.prior_mean}, {"prior_std", c.preference.prior_std},
                                           {"mcmc_chains", c.preference.mcmc_chains}, {"mcmc_burn_in", c.preference.mcmc_burn_in},
                                           {"mcmc_samples", c.preference.mcmc_samples}, {"mcmc_thin", c.preference.mcmc_thin},
                                           {"proposal_std", c.preference.proposal_std}, {"replay_seed", c.preference.replay_seed},
                                           {"session_state_filename", c.preference.session_state_filename}};
    return root;
}

double normalized_misc_penalty(double misc) {
    constexpr double kMiscMax = 10.0;
    constexpr double kWarningStartMisc = 0.75;
    constexpr double kPerceptibleDiscomfortMisc = 1.0;
    constexpr double kWarningWallWeight = 0.75;

    const double bounded_misc = clamp_value(misc, 0.0, kMiscMax);
    const double transition = clamp_value(
        (bounded_misc - kWarningStartMisc) /
            (kPerceptibleDiscomfortMisc - kWarningStartMisc),
        0.0, 1.0);
    const double smoothstep = transition * transition * transition *
        (transition * (transition * 6.0 - 15.0) + 10.0);
    const double severity_tail = bounded_misc / kMiscMax;
    return kWarningWallWeight * smoothstep +
        (1.0 - kWarningWallWeight) * severity_tail;
}

namespace {

struct HeadwayCandidate {
    int vehicle_id;
    double dx_m;
    double dy_m;
};

std::vector<HeadwayCandidate> select_headway_candidates(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    double max_distance_m,
    const std::vector<int>* allowed_vehicle_ids) {
    constexpr std::size_t kMaxHeadwayVehicles = 4;
    constexpr double kRearHeadwayDistanceM = 20.0;
    std::vector<HeadwayCandidate> candidates;
    if (max_distance_m <= 0.0 || road.lane_width_m <= 0.0) return candidates;

    const auto lane_centers = road.lane_centers();
    candidates.reserve(npcs.size());
    for (const auto& npc : npcs) {
        if (npc.lane_index < 0 || npc.lane_index >= road.lane_count) continue;
        if (allowed_vehicle_ids &&
            std::find(allowed_vehicle_ids->begin(), allowed_vehicle_ids->end(), npc.vehicle_id)
                == allowed_vehicle_ids->end()) {
            continue;
        }
        const double dx = npc.x_m - ego.x_m;
        if (dx <= -kRearHeadwayDistanceM || dx >= max_distance_m) continue;
        const double npc_y = lane_centers.at(static_cast<std::size_t>(npc.lane_index));
        candidates.push_back(HeadwayCandidate{npc.vehicle_id, dx, npc_y - ego.y_m});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const HeadwayCandidate& a, const HeadwayCandidate& b) {
                  const double a_distance_sq = a.dx_m * a.dx_m + a.dy_m * a.dy_m;
                  const double b_distance_sq = b.dx_m * b.dx_m + b.dy_m * b.dy_m;
                  return a_distance_sq < b_distance_sq;
              });
    if (candidates.size() > kMaxHeadwayVehicles) candidates.resize(kMaxHeadwayVehicles);
    return candidates;
}

}  // namespace

double normalized_headway_penalty(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    double max_distance_m,
    const std::vector<int>* allowed_vehicle_ids) {
    constexpr double kRearHeadwayDistanceM = 20.0;
    const auto candidates = select_headway_candidates(
        ego, npcs, road, max_distance_m, allowed_vehicle_ids);

    double penalty_sum = 0.0;
    for (const auto& candidate : candidates) {
        const double longitudinal_distance = candidate.dx_m >= 0.0
            ? max_distance_m
            : kRearHeadwayDistanceM;
        const double normalized_dx = std::min(
            std::abs(candidate.dx_m) / longitudinal_distance, 1.0);
        const double proximity = 1.0 - normalized_dx;
        const double normalized_dy = candidate.dy_m / road.lane_width_m;
        const double lateral_relevance = std::exp(-0.5 * normalized_dy * normalized_dy);
        penalty_sum += lateral_relevance * proximity * proximity;
    }
    return penalty_sum;
}

std::vector<int> headway_considered_vehicle_ids(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    double max_distance_m,
    const std::vector<int>* allowed_vehicle_ids) {
    const auto candidates = select_headway_candidates(
        ego, npcs, road, max_distance_m, allowed_vehicle_ids);
    std::vector<int> ids;
    ids.reserve(candidates.size());
    for (const auto& candidate : candidates) ids.push_back(candidate.vehicle_id);
    return ids;
}

namespace {

struct Planar2 {
    double x{0.0};
    double y{0.0};
};

double dot2(const Planar2& a, const Planar2& b) {
    return a.x * b.x + a.y * b.y;
}

double rectangle_projection_radius(
    double length_m, double width_m, double yaw_rad, const Planar2& axis) {
    const Planar2 longitudinal{std::cos(yaw_rad), std::sin(yaw_rad)};
    const Planar2 lateral{-std::sin(yaw_rad), std::cos(yaw_rad)};
    return 0.5 * length_m * std::abs(dot2(longitudinal, axis)) +
           0.5 * width_m * std::abs(dot2(lateral, axis));
}


}  // namespace

std::pair<double, double> minimum_2d_ttc_forward_gap(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    const VehicleConfig& vehicle,
    const SafetyConfig& safety) {
    double minimum_ttc = kInf;
    double minimum_gap = kInf;
    const auto centers = road.lane_centers();
    const double steering = clamp_value(
        ego.steering_rad, -vehicle.steering_max_rad, vehicle.steering_max_rad);
    const double beta = std::atan2(
        vehicle.rear_axle_to_cg_m * std::tan(steering), vehicle.wheelbase_m);
    const double velocity_direction = ego.yaw_rad + beta;
    const double ego_vx = ego.speed_mps * std::cos(velocity_direction);
    const double ego_vy = ego.speed_mps * std::sin(velocity_direction);
    for (const auto& npc : npcs) {
        if (npc.lane_index < 0 || npc.lane_index >= road.lane_count) continue;
        const double npc_y = centers.at(static_cast<std::size_t>(npc.lane_index));

        // Instantaneous TTC uses the same conservative pairwise ellipse as the
        // segment TTC. With zero yaw interval this is a rotated ellipse around
        // the current ego heading; relative motion is locally constant.
        const auto envelope = conservative_pairwise_ellipse(
            ego.yaw_rad, ego.yaw_rad, vehicle.length_m, vehicle.width_m,
            npc.length_m, npc.width_m);
        const double ec = std::cos(envelope.yaw_rad);
        const double es = std::sin(envelope.yaw_rad);
        auto rotate = [ec, es](double x, double y) {
            return EnvelopeVector2{x * ec + y * es, -x * es + y * ec};
        };
        const auto r = rotate(npc.x_m - ego.x_m, npc_y - ego.y_m);
        const auto v = rotate(npc.speed_mps - ego_vx, -ego_vy);
        const double a2 = envelope.semi_longitudinal_m * envelope.semi_longitudinal_m;
        const double b2 = envelope.semi_lateral_m * envelope.semi_lateral_m;
        const double c0 = r.x * r.x / a2 + r.y * r.y / b2 - 1.0;
        double ttc = kInf;
        if (c0 <= 0.0) {
            ttc = 0.0;
        } else {
            const double qa = v.x * v.x / a2 + v.y * v.y / b2;
            const double qb = 2.0 * (r.x * v.x / a2 + r.y * v.y / b2);
            const double discriminant = qb * qb - 4.0 * qa * c0;
            if (qa > 1e-18 && discriminant >= 0.0) {
                const double root = std::sqrt(std::max(0.0, discriminant));
                const double t1 = (-qb - root) / (2.0 * qa);
                const double t2 = (-qb + root) / (2.0 * qa);
                if (t2 >= 0.0) ttc = t1 >= 0.0 ? t1 : t2;
            }
        }
        minimum_ttc = std::min(minimum_ttc, ttc);

        // Independent emergency clearance trigger, expressed in the ego body's
        // current heading frame rather than global x / lane alignment.  Imagine
        // extending the ego rectangle straight forward along its current yaw.
        // Only NPC rectangles that overlap that forward corridor laterally can
        // contribute a bumper gap.  This prevents a diagonally lane-changing ego
        // from treating a nearby car beside its aimed path as a false "front"
        // obstacle merely because the car is close in global x.
        const Planar2 ego_forward{std::cos(ego.yaw_rad), std::sin(ego.yaw_rad)};
        const Planar2 ego_lateral{-std::sin(ego.yaw_rad), std::cos(ego.yaw_rad)};
        const Planar2 relative_position{npc.x_m - ego.x_m, npc_y - ego.y_m};

        const double lateral_center = dot2(relative_position, ego_lateral);
        const double ego_lateral_radius = rectangle_projection_radius(
            vehicle.length_m, vehicle.width_m, ego.yaw_rad, ego_lateral);
        const double npc_lateral_radius = rectangle_projection_radius(
            npc.length_m, npc.width_m, 0.0, ego_lateral);
        const double corridor_half_width =
            ego_lateral_radius + npc_lateral_radius + safety.lateral_buffer_m;
        if (std::abs(lateral_center) > corridor_half_width) continue;

        const double forward_center = dot2(relative_position, ego_forward);
        if (forward_center <= 0.0) continue;
        const double ego_forward_radius = rectangle_projection_radius(
            vehicle.length_m, vehicle.width_m, ego.yaw_rad, ego_forward);
        const double npc_forward_radius = rectangle_projection_radius(
            npc.length_m, npc.width_m, 0.0, ego_forward);
        const double gap = forward_center - ego_forward_radius - npc_forward_radius;
        if (gap >= 0.0) minimum_gap = std::min(minimum_gap, gap);
    }
    return {minimum_ttc, minimum_gap};
}

double minimum_body_clearance(
    const VehicleState& ego,
    const std::vector<NPCVehicle>& npcs,
    const RoadConfig& road,
    const VehicleConfig& vehicle) {
    if (npcs.empty()) return kInf;
    const auto ego_rect = rectangle_corners(
        ego.x_m, ego.y_m, ego.yaw_rad, vehicle.length_m, vehicle.width_m);
    const auto lanes = road.lane_centers();
    double best = kInf;
    for (const auto& npc : npcs) {
        if (npc.lane_index < 0 || npc.lane_index >= road.lane_count) continue;
        const auto npc_rect = rectangle_corners(
            npc.x_m, lanes.at(static_cast<std::size_t>(npc.lane_index)), 0.0,
            npc.length_m, npc.width_m);
        best = std::min(best, rectangle_clearance(ego_rect, npc_rect));
    }
    return best;
}

double normalized_ttc_penalty(double ttc_s, double reference_ttc_s) {
    if (!(reference_ttc_s > 0.0)) return 0.0;
    if (!std::isfinite(ttc_s)) return 0.0;
    const double bounded = std::max(0.0, ttc_s);
    const double normalized = std::min(bounded / reference_ttc_s, 1.0);
    const double deficit = 1.0 - normalized;
    return deficit * deficit;
}

BicycleModel::BicycleModel(VehicleConfig config) : config_(config) {}

std::array<double, 5> BicycleModel::derivative(
    const VehicleState& state, const VehicleControl& control) const {
    const double delta = clamp_value(control.steering_rad, -config_.steering_max_rad, config_.steering_max_rad);
    const double accel = clamp_value(control.accel_mps2, config_.accel_min_mps2, config_.accel_max_mps2);
    const double beta = std::atan2(config_.rear_axle_to_cg_m * std::tan(delta), config_.wheelbase_m);
    const double yaw_rate = state.speed_mps * std::cos(beta) * std::tan(delta) / config_.wheelbase_m;
    return {state.speed_mps * std::cos(state.yaw_rad + beta),
            state.speed_mps * std::sin(state.yaw_rad + beta),
            yaw_rate, accel, 0.0};
}

std::pair<VehicleState, VehicleMotion> BicycleModel::step(
    const VehicleState& state, const VehicleControl& control, double dt_s,
    std::optional<double> previous_steering) const {
    const double previous_delta = previous_steering.value_or(state.steering_rad);
    const double requested = clamp_value(control.steering_rad, -config_.steering_max_rad, config_.steering_max_rad);
    const double max_change = config_.steering_rate_max_radps * dt_s;
    const double delta = clamp_value(requested, previous_delta - max_change, previous_delta + max_change);
    const double accel = clamp_value(control.accel_mps2, config_.accel_min_mps2, config_.accel_max_mps2);
    const VehicleControl applied{accel, delta};
    const auto k1 = derivative(state, applied);
    VehicleState mid{state.x_m + 0.5 * dt_s * k1[0],
                     state.y_m + 0.5 * dt_s * k1[1],
                     state.yaw_rad + 0.5 * dt_s * k1[2],
                     std::max(0.0, state.speed_mps + 0.5 * dt_s * k1[3]), delta};
    const auto k2 = derivative(mid, applied);
    VehicleState next{state.x_m + dt_s * k2[0], state.y_m + dt_s * k2[1],
                      wrap_angle(state.yaw_rad + dt_s * k2[2]),
                      std::max(config_.speed_min_mps, state.speed_mps + dt_s * k2[3]), delta};
    const double yaw_rate = k2[2];
    const double lateral = next.speed_mps * yaw_rate;
    VehicleMotion motion{Vec3{accel, lateral, 0.0}, Vec3{0.0, 0.0, yaw_rate},
                         yaw_rate, accel, lateral};
    return {next, motion};
}

TrafficModel::TrafficModel(RoadConfig road, TrafficConfig config,
                           VehicleConfig vehicle, double ego_initial_x_m)
    : road_(road), config_(config), vehicle_(vehicle), ego_initial_x_m_(ego_initial_x_m) {
    vehicles_ = generate();
}

std::vector<NPCVehicle> TrafficModel::generate() {
    std::mt19937_64 rng(static_cast<std::uint64_t>(config_.seed));
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 0.55);
    std::vector<NPCVehicle> result;
    const double window_start = ego_initial_x_m_ - config_.population_behind_m;
    const double window_span = config_.population_behind_m + config_.population_ahead_m;
    const int base = config_.npc_count / road_.lane_count;
    const int remainder = config_.npc_count % road_.lane_count;
    const std::array<double, 3> phase_ahead{80.0, 42.0, 65.0};
    int id = 0;
    for (int lane = 0; lane < road_.lane_count; ++lane) {
        const int count = base + (lane < remainder ? 1 : 0);
        if (count <= 0) continue;
        const double spacing = window_span / count;
        lane_spacing_[lane] = spacing;
        const double phase = ego_initial_x_m_ + phase_ahead.at(static_cast<std::size_t>(lane));
        std::vector<double> positions;
        for (int k = 0; k < count; ++k) {
            double x = phase + k * spacing;
            x = window_start + std::fmod(std::fmod(x - window_start, window_span) + window_span, window_span);
            positions.push_back(x);
        }
        std::sort(positions.begin(), positions.end());
        const double max_jitter = config_.placement_jitter_fraction * spacing;
        for (double& x : positions) {
            const bool slow = lane == 1 && std::abs(x - (ego_initial_x_m_ + 42.0)) < 1e-8;
            if (!slow) x += (2.0 * unit(rng) - 1.0) * max_jitter;
        }
        std::sort(positions.begin(), positions.end());
        for (double x : positions) {
            const bool slow = lane == 1 && std::abs(x - (ego_initial_x_m_ + 42.0)) < 1e-8;
            double desired = 13.8;
            double speed = 13.2;
            if (!slow) {
                desired = config_.desired_speed_min_mps + unit(rng) *
                    (config_.desired_speed_max_mps - config_.desired_speed_min_mps);
                speed = std::max(7.0, desired + normal(rng));
            }
            result.push_back(NPCVehicle{id++, lane, x, speed, desired,
                                        vehicle_.length_m, vehicle_.width_m, 0});
        }
    }
    return result;
}

std::vector<NPCVehicle> TrafficModel::vehicles() const { return vehicles_; }
std::vector<NPCVehicle> TrafficModel::surrounding(const VehicleState& ego) const {
    std::vector<NPCVehicle> result;
    for (const auto& car : vehicles_) {
        const double dx = car.x_m - ego.x_m;
        if (-config_.surrounding_rear_m <= dx && dx <= config_.surrounding_forward_m) result.push_back(car);
    }
    return result;
}

std::optional<NPCVehicle> TrafficModel::leader_in_lane(
    const NPCVehicle& car, const std::vector<NPCVehicle>& source) const {
    std::optional<NPCVehicle> leader;
    for (const auto& other : source) {
        if (other.vehicle_id == car.vehicle_id || other.lane_index != car.lane_index || other.x_m <= car.x_m) continue;
        if (!leader || other.x_m < leader->x_m) leader = other;
    }
    return leader;
}

std::optional<NPCVehicle> TrafficModel::ego_leader_for(
    const NPCVehicle& car, const VehicleState& ego) const {
    if (ego.x_m <= car.x_m) return std::nullopt;
    const auto centers = road_.lane_centers();
    const double npc_y = centers.at(static_cast<std::size_t>(car.lane_index));
    const double ego_half_y = 0.5 * vehicle_.length_m * std::abs(std::sin(ego.yaw_rad)) +
                              0.5 * vehicle_.width_m * std::abs(std::cos(ego.yaw_rad));
    if (std::abs(ego.y_m - npc_y) > ego_half_y + 0.5 * car.width_m) return std::nullopt;
    return NPCVehicle{-1, car.lane_index, ego.x_m, ego.speed_mps, ego.speed_mps,
                      vehicle_.length_m, vehicle_.width_m, 0};
}

double TrafficModel::idm_acceleration(
    const NPCVehicle& car, const std::optional<NPCVehicle>& leader) const {
    const double free_term = std::pow(car.speed_mps / std::max(car.desired_speed_mps, 0.1), config_.idm_delta);
    double interaction = 0.0;
    if (leader) {
        const double gap = std::max(0.5, leader->x_m - car.x_m - 0.5 * (leader->length_m + car.length_m));
        const double closing = car.speed_mps - leader->speed_mps;
        const double desired_gap = config_.idm_min_gap_m + std::max(
            0.0, car.speed_mps * config_.idm_time_headway_s +
            car.speed_mps * closing /
                (2.0 * std::sqrt(config_.idm_max_accel_mps2 * config_.idm_comfort_brake_mps2)));
        interaction = std::pow(desired_gap / gap, 2.0);
    }
    return clamp_value(config_.idm_max_accel_mps2 * (1.0 - free_term - interaction),
                       -4.0, config_.idm_max_accel_mps2);
}

void TrafficModel::recycle_behind(double ego_x_m) {
    const double threshold = ego_x_m - config_.population_behind_m;
    for (int lane = 0; lane < road_.lane_count; ++lane) {
        std::vector<NPCVehicle*> lane_cars;
        for (auto& car : vehicles_) if (car.lane_index == lane) lane_cars.push_back(&car);
        std::sort(lane_cars.begin(), lane_cars.end(), [](auto* a, auto* b){ return a->x_m < b->x_m; });
        if (lane_cars.empty()) continue;
        const double spacing = lane_spacing_.at(lane);
        while (!lane_cars.empty() && lane_cars.front()->x_m < threshold) {
            NPCVehicle* car = lane_cars.front();
            lane_cars.erase(lane_cars.begin());
            const double furthest = lane_cars.empty() ? ego_x_m + config_.population_ahead_m : lane_cars.back()->x_m;
            car->x_m = std::max(furthest + spacing, ego_x_m + config_.population_ahead_m - 0.5 * spacing);
            car->speed_mps = std::min(car->speed_mps, car->desired_speed_mps);
            ++car->recycle_count;
            lane_cars.push_back(car);
            std::sort(lane_cars.begin(), lane_cars.end(), [](auto* a, auto* b){ return a->x_m < b->x_m; });
        }
    }
}

void TrafficModel::step(double dt_s, const VehicleState& ego) {
    std::map<int, double> acceleration;
    for (const auto& car : vehicles_) {
        auto leader = leader_in_lane(car, vehicles_);
        auto ego_leader = ego_leader_for(car, ego);
        if (ego_leader && (!leader || ego_leader->x_m < leader->x_m)) leader = ego_leader;
        acceleration[car.vehicle_id] = idm_acceleration(car, leader);
    }
    for (auto& car : vehicles_) {
        car.speed_mps = std::max(0.0, car.speed_mps + acceleration[car.vehicle_id] * dt_s);
        car.x_m += car.speed_mps * dt_s;
    }
    recycle_behind(ego.x_m);
}

std::vector<std::vector<NPCVehicle>> TrafficModel::predict(
    int horizon_steps, double dt_s, const VehicleState& ego) const {
    std::vector<NPCVehicle> predicted = vehicles_;
    // Any vehicle visible at the current decision instant remains in every
    // prediction stage. This prevents candidate-dependent ego braking from
    // making a currently relevant rear vehicle disappear merely because the
    // nominal constant-speed ego reference used for culling moves away. New
    // vehicles may still enter the normal surrounding window in later stages.
    std::set<int> persistent_visible_ids;
    for (const auto& car : vehicles_) {
        const double dx = car.x_m - ego.x_m;
        if (-config_.surrounding_rear_m <= dx && dx <= config_.surrounding_forward_m) {
            persistent_visible_ids.insert(car.vehicle_id);
        }
    }
    std::vector<std::vector<NPCVehicle>> stages;
    stages.reserve(static_cast<std::size_t>(horizon_steps));
    for (int stage = 0; stage < horizon_steps; ++stage) {
        std::map<int, double> acceleration;
        for (const auto& car : predicted) acceleration[car.vehicle_id] = idm_acceleration(car, leader_in_lane(car, predicted));
        for (auto& car : predicted) {
            car.speed_mps = std::max(0.0, car.speed_mps + acceleration[car.vehicle_id] * dt_s);
            car.x_m += car.speed_mps * dt_s;
        }
        const double reference_x = ego.x_m + ego.speed_mps * (stage + 1) * dt_s;
        std::vector<NPCVehicle> visible;
        for (const auto& car : predicted) {
            const double dx = car.x_m - reference_x;
            if (persistent_visible_ids.count(car.vehicle_id) ||
                (-config_.surrounding_rear_m <= dx && dx <= config_.surrounding_forward_m)) {
                visible.push_back(car);
            }
        }
        stages.push_back(std::move(visible));
    }
    return stages;
}

std::pair<double, double> PassengerModel::defaults_for(const std::string& name) {
    if (name == "Alice") return passenger_rules::alice_defaults();
    if (name == "Bob") return passenger_rules::bob_defaults();
    if (name == "Zoey") return passenger_rules::zoey_defaults();
    throw std::runtime_error("Unknown passenger rule file: " + name);
}

PassengerModel::PassengerModel(std::string name, double k1, double t1_s,
                               double importance_lambda, SVCConfig svc_config)
    : name_(std::move(name)), k1_(k1), t1_s_(t1_s),
      importance_lambda_(importance_lambda), svc_config_(svc_config) {
    if (k1_ <= 0.0 || t1_s_ <= 0.0 || importance_lambda_ <= 0.0) {
        throw std::runtime_error("Passenger parameters must be positive");
    }
}

std::string PassengerModel::initial_vision_mode() const {
    if (name_ == "Alice") return passenger_rules::alice_initial_vision_mode();
    if (name_ == "Bob") return passenger_rules::bob_initial_vision_mode();
    if (name_ == "Zoey") return passenger_rules::zoey_initial_vision_mode();
    throw std::runtime_error("Unknown passenger: " + name_);
}

std::string PassengerModel::update_vision_mode(const PassengerState& state) const {
    if (name_ == "Alice") return passenger_rules::alice_update_vision_mode(state);
    if (name_ == "Bob") return passenger_rules::bob_update_vision_mode(state);
    if (name_ == "Zoey") return passenger_rules::zoey_update_vision_mode(state);
    throw std::runtime_error("Unknown passenger: " + name_);
}

double PassengerModel::emotion_score(const VehicleState& ego,
                                      const PassengerState& state,
                                      const VehicleMotion& motion) const {
    if (name_ == "Alice") return passenger_rules::alice_emotion(ego, state, motion);
    if (name_ == "Bob") return passenger_rules::bob_emotion(ego, state, motion);
    if (name_ == "Zoey") return passenger_rules::zoey_emotion(ego, state, motion);
    throw std::runtime_error("Unknown passenger: " + name_);
}

PassengerState PassengerModel::initial_state(const VehicleState& ego) const {
    PassengerState state;
    const Vec3 gravity{0.0, 0.0, svc_config_.gravity_mps2};
    state.svc.sensed_vertical = gravity;
    state.svc.estimated_vertical = gravity;
    state.svc.integrated_vertical_conflict = gravity / svc_config_.k_vc;
    state.vision_mode = initial_vision_mode();
    state.emotion = emotion_score(ego, state, VehicleMotion{});
    return state;
}

std::pair<SVCState, double> PassengerModel::svc_step(
    const SVCState& initial, const VehicleMotion& motion,
    const std::string& vision_mode, double dt_s) const {
    auto second_order_hp = [](const Vec3& input, const Vec3& lp1, const Vec3& lp2,
                              double tau, double h) {
        const double alpha = std::exp(-h / tau);
        const Vec3 new_lp1 = input + (lp1 - input) * alpha;
        const Vec3 hp1 = input - new_lp1;
        const Vec3 new_lp2 = hp1 + (lp2 - hp1) * alpha;
        const Vec3 hp2 = hp1 - new_lp2;
        return std::tuple<Vec3, Vec3, Vec3>{hp2, new_lp1, new_lp2};
    };
    SVCState state = initial;
    const int substeps = std::max(1, static_cast<int>(std::ceil(dt_s / svc_config_.integration_substep_s)));
    const double h = dt_s / substeps;
    double conflict = 0.0;
    for (int sub = 0; sub < substeps; ++sub) {
        const Vec3 accel = motion.inertial_accel_body_mps2;
        const Vec3 omega = motion.angular_velocity_body_radps;
        const bool visual_enabled = vision_mode != "closed";
        const Vec3 omega_vis = vision_mode == "external" ? omega : Vec3{};
        const Vec3 gravity{0.0, 0.0, svc_config_.gravity_mps2};
        const Vec3 specific_force = accel + gravity;
        auto [sensed_omega, actual_lp1, actual_lp2] = second_order_hp(
            omega, state.actual_scc_lp_1, state.actual_scc_lp_2, svc_config_.tau_scc_s, h);
        const double alpha = std::exp(-h / svc_config_.tau_scc_s);
        const double direct = alpha * alpha;
        const Vec3 offset = state.internal_scc_lp_1 * (-direct) + state.internal_scc_lp_2 * (-alpha);
        const double visual_gain = visual_enabled ? svc_config_.k_omega_vis : 0.0;
        const Vec3 numerator = svc_config_.k_omega * omega
            + svc_config_.k_omega_c * (sensed_omega - offset)
            + visual_gain * omega_vis;
        const double denominator = 1.0 + visual_gain + svc_config_.k_omega_c * direct;
        const Vec3 estimated_omega = numerator / denominator;
        auto [estimated_sensed_omega, internal_lp1, internal_lp2] = second_order_hp(
            estimated_omega, state.internal_scc_lp_1, state.internal_scc_lp_2,
            svc_config_.tau_scc_s, h);
        const Vec3 estimated_accel_input = svc_config_.k_a * accel
            + svc_config_.k_ac * state.integrated_accel_conflict;
        const Vec3 estimated_vertical_input = svc_config_.k_vc * state.integrated_vertical_conflict
            + svc_config_.k_g_vis * state.integrated_visual_vertical_conflict;
        const Vec3 estimated_specific_force = estimated_accel_input + estimated_vertical_input;
        const Vec3 sensed_vertical_dot = (specific_force - state.sensed_vertical) / svc_config_.tau_vertical_s
            - cross(sensed_omega, state.sensed_vertical);
        const Vec3 estimated_vertical_dot = (estimated_specific_force - state.estimated_vertical) / svc_config_.tau_vertical_s
            - cross(estimated_sensed_omega, state.estimated_vertical);
        const Vec3 sensed_vertical = state.sensed_vertical + h * sensed_vertical_dot;
        const Vec3 estimated_vertical = state.estimated_vertical + h * estimated_vertical_dot;
        const Vec3 sensed_acceleration = specific_force - sensed_vertical;
        const Vec3 estimated_acceleration = estimated_specific_force - estimated_vertical;
        const Vec3 accel_conflict = sensed_acceleration - estimated_acceleration;
        const Vec3 vertical_conflict = sensed_vertical - estimated_vertical;
        state.sensed_vertical = sensed_vertical;
        state.estimated_vertical = estimated_vertical;
        state.actual_scc_lp_1 = actual_lp1;
        state.actual_scc_lp_2 = actual_lp2;
        state.internal_scc_lp_1 = internal_lp1;
        state.internal_scc_lp_2 = internal_lp2;
        state.integrated_accel_conflict += h * accel_conflict;
        state.integrated_vertical_conflict += h * vertical_conflict;
        state.last_estimated_angular_velocity = estimated_omega;
        conflict = norm(vertical_conflict);
    }
    return {state, conflict};
}

std::pair<AM2State, double> PassengerModel::am2_step(
    const AM2State& state, double conflict_mps2, double dt_s) const {
    const double c = std::max(0.0, conflict_mps2);
    const double k2 = 5.0 * k1_;
    const double t2 = 7.0 * t1_s_;
    const double e1 = std::exp(-dt_s / t1_s_);
    const double e2 = std::exp(-dt_s / t2);
    const double z2_target = k2 * c;
    double z2 = z2_target + (state.z2 - z2_target) * e2;
    const double a = z2_target;
    const double b = state.z2 - a;
    const double rate_difference = 1.0 / t1_s_ - 1.0 / t2;
    const double transient = std::abs(rate_difference) < 1e-12
        ? dt_s * e1 : (e2 - e1) / rate_difference;
    double z1 = state.z1 * e1 + k1_ * c * a * (1.0 - e1)
        + (k1_ * c / t1_s_) * b * transient;
    z1 = std::max(0.0, z1);
    z2 = std::max(0.0, z2);
    return {AM2State{z1, z2}, std::pow(std::max(0.0, z1 + z2), 0.4)};
}

std::pair<PassengerState, PassengerOutput> PassengerModel::step(
    const PassengerState& prior, const VehicleState& ego,
    const VehicleMotion& motion, double dt_s) const {
    PassengerState next = prior;
    next.vision_mode = update_vision_mode(prior);
    auto [svc, conflict] = svc_step(prior.svc, motion, next.vision_mode, dt_s);
    auto [am2, misc] = am2_step(prior.am2, conflict, dt_s);
    next.svc = svc;
    next.am2 = am2;
    next.conflict_mps2 = conflict;
    next.misc = misc;
    next.emotion = emotion_score(ego, next, motion);
    return {next, PassengerOutput{misc, conflict, next.emotion,
                                  next.vision_mode, am2.z1, am2.z2}};
}

MPCController::MPCController(const Config& config,
                             const BicycleModel& vehicle_model,
                             const std::vector<PassengerModel>& passengers)
    : config_(config), vehicle_model_(vehicle_model), passengers_(passengers) {}

std::vector<double> MPCController::initial_decision(const VehicleState& ego) const {
    std::vector<double> decision(static_cast<std::size_t>(2 * config_.mpc.control_blocks), 0.0);
    // Initialization only: choose a reachable steering that tends to remove any
    // already accumulated yaw. It is not a cost term.
    const double correction = clamp_value(
        -0.45 * ego.yaw_rad,
        -config_.vehicle.steering_max_rad,
        config_.vehicle.steering_max_rad);
    for (int block = 0; block < config_.mpc.control_blocks; ++block) {
        decision[static_cast<std::size_t>(2 * block)] = 0.0;
        decision[static_cast<std::size_t>(2 * block + 1)] = correction;
    }
    return decision;
}

std::vector<double> MPCController::warm_start_decision(
    const VehicleState& ego) const {
    const std::vector<double> neutral = initial_decision(ego);
    const std::size_t expected_size =
        static_cast<std::size_t>(2 * config_.mpc.control_blocks);
    if (previous_optimal_decision_.size() != expected_size ||
        config_.mpc.horizon_steps <= 0 || config_.mpc.control_blocks <= 0) {
        return neutral;
    }

    // Shift the previous optimal horizon forward by one MPC stage, append a
    // neutral tail (zero acceleration + global-forward steering correction),
    // then project the shifted stage sequence back onto the existing control
    // blocks.  This preserves the current block parameterization while giving
    // SLSQP continuity from the previous solve.
    std::vector<VehicleControl> shifted = expand_decision(previous_optimal_decision_);
    if (shifted.empty()) return neutral;
    shifted.erase(shifted.begin());
    const auto neutral_controls = expand_decision(neutral);
    shifted.push_back(neutral_controls.back());

    std::vector<double> decision(expected_size, 0.0);
    std::vector<int> counts(static_cast<std::size_t>(config_.mpc.control_blocks), 0);
    for (int stage = 0; stage < config_.mpc.horizon_steps; ++stage) {
        const int block = std::min(
            config_.mpc.control_blocks - 1,
            stage * config_.mpc.control_blocks / config_.mpc.horizon_steps);
        const auto& control = shifted.at(static_cast<std::size_t>(stage));
        decision.at(static_cast<std::size_t>(2 * block)) += control.accel_mps2;
        decision.at(static_cast<std::size_t>(2 * block + 1)) += control.steering_rad;
        ++counts.at(static_cast<std::size_t>(block));
    }
    for (int block = 0; block < config_.mpc.control_blocks; ++block) {
        const int count = counts.at(static_cast<std::size_t>(block));
        if (count <= 0) {
            decision.at(static_cast<std::size_t>(2 * block)) =
                neutral.at(static_cast<std::size_t>(2 * block));
            decision.at(static_cast<std::size_t>(2 * block + 1)) =
                neutral.at(static_cast<std::size_t>(2 * block + 1));
            continue;
        }
        decision.at(static_cast<std::size_t>(2 * block)) /= count;
        decision.at(static_cast<std::size_t>(2 * block + 1)) /= count;
    }
    return decision;
}

std::vector<VehicleControl> MPCController::expand_decision(
    const std::vector<double>& decision) const {
    std::vector<VehicleControl> controls;
    controls.reserve(static_cast<std::size_t>(config_.mpc.horizon_steps));
    for (int stage = 0; stage < config_.mpc.horizon_steps; ++stage) {
        const int block = std::min(
            config_.mpc.control_blocks - 1,
            stage * config_.mpc.control_blocks / config_.mpc.horizon_steps);
        controls.push_back(VehicleControl{
            decision.at(static_cast<std::size_t>(2 * block)),
            decision.at(static_cast<std::size_t>(2 * block + 1)),
        });
    }
    return controls;
}

MPCController::Evaluation MPCController::evaluate(
    const std::vector<double>& decision,
    const VehicleState& ego,
    const std::vector<PassengerState>& passenger_states,
    const std::vector<NPCVehicle>& current_npcs,
    const std::vector<std::vector<NPCVehicle>>& npc_predictions) const {
    Evaluation evaluation;
    evaluation.controls = expand_decision(decision);
    VehicleState state = ego;
    std::vector<PassengerState> p_states = passenger_states;
    const auto weights = config_.mpc.active_weights();
    const double lambda_sum = std::accumulate(
        passengers_.begin(), passengers_.end(), 0.0,
        [](double total, const PassengerModel& passenger) {
            return total + passenger.importance_lambda();
        });
    double previous_steering = ego.steering_rad;
    const auto lane_centers = config_.road.lane_centers();

    for (int stage = 0; stage < config_.mpc.horizon_steps; ++stage) {
        const VehicleState segment_start_state = state;
        const auto [next_state, motion] = vehicle_model_.step(
            state, evaluation.controls.at(static_cast<std::size_t>(stage)),
            config_.mpc.dt_s, previous_steering);
        state = next_state;
        previous_steering = state.steering_rad;
        evaluation.states.push_back(state);
        evaluation.motions.push_back(motion);

        std::vector<double> stage_misc;
        for (std::size_t passenger_index = 0; passenger_index < passengers_.size(); ++passenger_index) {
            auto [next_passenger_state, output] = passengers_[passenger_index].step(
                p_states[passenger_index], state, motion, config_.mpc.dt_s);
            p_states[passenger_index] = next_passenger_state;
            stage_misc.push_back(output.misc);
        }
        evaluation.misc.push_back(stage_misc);

        const double speed_error =
            (config_.vehicle.speed_max_mps - state.speed_mps) /
            config_.vehicle.speed_max_mps;
        evaluation.objective.speed += weights.speed * speed_error * speed_error;
        if (weights.sickness > 0.0) {
            double sickness = 0.0;
            for (std::size_t passenger_index = 0; passenger_index < passengers_.size(); ++passenger_index) {
                sickness += passengers_[passenger_index].importance_lambda() / lambda_sum
                    * normalized_misc_penalty(stage_misc[passenger_index]);
            }
            evaluation.objective.sickness += weights.sickness * sickness;
        }
        if (weights.acceleration > 0.0) {
            const double longitudinal_scale = motion.longitudinal_accel_mps2 >= 0.0
                ? config_.vehicle.accel_max_mps2
                : std::abs(config_.vehicle.accel_min_mps2);
            const double normalized_longitudinal =
                motion.longitudinal_accel_mps2 / longitudinal_scale;
            const double normalized_lateral =
                motion.lateral_accel_mps2 / config_.vehicle.lateral_accel_max_mps2;
            evaluation.objective.acceleration += weights.acceleration * 0.5 *
                (normalized_longitudinal * normalized_longitudinal +
                 normalized_lateral * normalized_lateral);
        }

        const auto road_margins = rectangle_road_margins(
            state, config_.vehicle, config_.road.y_min(), config_.road.y_max());
        evaluation.margins.push_back(road_margins.first);
        evaluation.margins.push_back(road_margins.second);

        evaluation.margins.push_back(
            state.y_m - config_.road.effective_ego_center_y_min(config_.vehicle.width_m));
        evaluation.margins.push_back(
            config_.road.effective_ego_center_y_max(config_.vehicle.width_m) - state.y_m);
        evaluation.margins.push_back(state.speed_mps - config_.vehicle.speed_min_mps);
        evaluation.margins.push_back(config_.vehicle.speed_max_mps - state.speed_mps);
        evaluation.margins.push_back(config_.mpc.max_abs_yaw_rad - std::abs(state.yaw_rad));
        evaluation.margins.push_back(
            config_.vehicle.lateral_accel_max_mps2 - std::abs(motion.lateral_accel_mps2));
        const double prior_delta = stage == 0 ? ego.steering_rad
            : evaluation.controls.at(static_cast<std::size_t>(stage - 1)).steering_rad;
        evaluation.margins.push_back(
            config_.vehicle.steering_rate_max_radps -
            std::abs(evaluation.controls.at(static_cast<std::size_t>(stage)).steering_rad - prior_delta)
                / config_.mpc.dt_s);

        if (weights.ttc > 0.0 &&
            stage < static_cast<int>(npc_predictions.size())) {
            // One analytic, conservative TTC evaluation per 0.25 s MPC stage.
            // The rotated ellipse encloses every rectangle-overlap configuration
            // across this segment's yaw interval, so it can be conservative but
            // cannot miss a physical overlap under the same segment model.
            const auto& segment_start_npcs = stage == 0
                ? current_npcs
                : npc_predictions[static_cast<std::size_t>(stage - 1)];
            const auto& segment_end_npcs = npc_predictions[static_cast<std::size_t>(stage)];
            const double stage_ttc = conservative_segment_minimum_ttc(
                segment_start_state, state, segment_start_npcs, segment_end_npcs,
                config_.mpc.dt_s, config_);
            evaluation.objective.ttc += weights.ttc * normalized_ttc_penalty(
                stage_ttc, config_.mpc.ttc_cost_threshold_s);
        }
    }
    return evaluation;
}

struct MPCController::SolverContext {
    SolverContext(const MPCController* controller_in,
                  const VehicleState* ego_in,
                  const std::vector<PassengerState>* passenger_states_in,
                  const std::vector<NPCVehicle>* current_npcs_in,
                  const std::vector<std::vector<NPCVehicle>>* npc_predictions_in,
                  std::vector<double> lower_bounds_in,
                  std::vector<double> upper_bounds_in)
        : controller(controller_in), ego(ego_in),
          passenger_states(passenger_states_in), current_npcs(current_npcs_in),
          npc_predictions(npc_predictions_in),
          lower_bounds(std::move(lower_bounds_in)),
          upper_bounds(std::move(upper_bounds_in)) {}

    const MPCController* controller{nullptr};
    const VehicleState* ego{nullptr};
    const std::vector<PassengerState>* passenger_states{nullptr};
    const std::vector<NPCVehicle>* current_npcs{nullptr};
    const std::vector<std::vector<NPCVehicle>>* npc_predictions{nullptr};
    std::vector<double> lower_bounds;
    std::vector<double> upper_bounds;

    mutable bool base_valid{false};
    mutable std::vector<double> base_x;
    mutable Evaluation base_evaluation;
    mutable bool finite_differences_valid{false};
    mutable std::vector<Evaluation> perturbed_evaluations;
    mutable std::vector<double> perturbations;

    const Evaluation& evaluation(const double* x, unsigned n) const {
        const std::vector<double> values(x, x + n);
        if (!base_valid || values != base_x) {
            base_x = values;
            base_evaluation = controller->evaluate(
                base_x, *ego, *passenger_states, *current_npcs, *npc_predictions);
            base_valid = true;
            finite_differences_valid = false;
        }
        return base_evaluation;
    }

    void prepare_finite_differences(const double* x, unsigned n) const {
        (void)evaluation(x, n);
        if (finite_differences_valid) return;

        perturbed_evaluations.clear();
        perturbations.clear();
        perturbed_evaluations.reserve(n);
        perturbations.reserve(n);
        for (unsigned dimension = 0; dimension < n; ++dimension) {
            std::vector<double> candidate = base_x;
            const double scale = std::max(1.0, std::abs(base_x[dimension]));
            double step = controller->config_.mpc.solver_fd_step * scale;
            if (base_x[dimension] + step <= upper_bounds[dimension]) {
                candidate[dimension] += step;
            } else if (base_x[dimension] - step >= lower_bounds[dimension]) {
                step = -step;
                candidate[dimension] += step;
            } else {
                const double positive_room = upper_bounds[dimension] - base_x[dimension];
                const double negative_room = lower_bounds[dimension] - base_x[dimension];
                step = std::abs(positive_room) >= std::abs(negative_room)
                    ? positive_room : negative_room;
                candidate[dimension] += step;
            }
            if (std::abs(step) < 1e-12) {
                step = 1.0;
                perturbed_evaluations.push_back(base_evaluation);
            } else {
                perturbed_evaluations.push_back(controller->evaluate(
                    candidate, *ego, *passenger_states, *current_npcs, *npc_predictions));
            }
            perturbations.push_back(step);
        }
        finite_differences_valid = true;
    }
};

double MPCController::nlopt_objective(
    unsigned n, const double* x, double* gradient, void* data) {
    auto& context = *static_cast<SolverContext*>(data);
    const Evaluation& base = context.evaluation(x, n);
    const double value = base.objective.total();
    if (!std::isfinite(value)) return 1e30;

    if (gradient != nullptr) {
        context.prepare_finite_differences(x, n);
        for (unsigned dimension = 0; dimension < n; ++dimension) {
            const double step = context.perturbations[dimension];
            gradient[dimension] = std::abs(step) < 1e-12
                ? 0.0
                : (context.perturbed_evaluations[dimension].objective.total() - value) / step;
            if (!std::isfinite(gradient[dimension])) gradient[dimension] = 0.0;
        }
    }
    return value;
}

void MPCController::nlopt_constraints(
    unsigned m, double* result, unsigned n, const double* x,
    double* gradient, void* data) {
    auto& context = *static_cast<SolverContext*>(data);
    const Evaluation& base = context.evaluation(x, n);
    if (base.margins.size() != m) {
        for (unsigned constraint = 0; constraint < m; ++constraint) {
            result[constraint] = 1e6;
        }
        if (gradient != nullptr) {
            std::fill(gradient, gradient + static_cast<std::size_t>(m) * n, 0.0);
        }
        return;
    }

    // NLopt uses g(x) <= 0. The simulator stores feasible margins as margin >= 0.
    for (unsigned constraint = 0; constraint < m; ++constraint) {
        const double margin = base.margins[constraint];
        result[constraint] = std::isfinite(margin) ? -margin : 1e6;
    }

    if (gradient != nullptr) {
        context.prepare_finite_differences(x, n);
        for (unsigned dimension = 0; dimension < n; ++dimension) {
            const double step = context.perturbations[dimension];
            const auto& perturbed = context.perturbed_evaluations[dimension];
            for (unsigned constraint = 0; constraint < m; ++constraint) {
                double derivative = 0.0;
                if (std::abs(step) >= 1e-12 && perturbed.margins.size() == m) {
                    derivative =
                        -(perturbed.margins[constraint] - base.margins[constraint]) / step;
                }
                gradient[static_cast<std::size_t>(constraint) * n + dimension] =
                    std::isfinite(derivative) ? derivative : 0.0;
            }
        }
    }
}

namespace {

const char* nlopt_result_name(nlopt_result result) {
    switch (result) {
        case NLOPT_SUCCESS: return "success";
        case NLOPT_STOPVAL_REACHED: return "stop value reached";
        case NLOPT_FTOL_REACHED: return "function tolerance reached";
        case NLOPT_XTOL_REACHED: return "parameter tolerance reached";
        case NLOPT_MAXEVAL_REACHED: return "maximum evaluations reached";
        case NLOPT_MAXTIME_REACHED: return "maximum time reached";
        case NLOPT_FAILURE: return "generic failure";
        case NLOPT_INVALID_ARGS: return "invalid arguments";
        case NLOPT_OUT_OF_MEMORY: return "out of memory";
        case NLOPT_ROUNDOFF_LIMITED: return "roundoff limited";
        case NLOPT_FORCED_STOP: return "forced stop";
        default: return "unknown result";
    }
}

}  // namespace

MPCResult MPCController::solve(
    const VehicleState& ego,
    const std::vector<PassengerState>& passenger_states,
    const std::vector<NPCVehicle>& current_npcs,
    const std::vector<std::vector<NPCVehicle>>& npc_predictions) {
    // Warm-start from the previous successful MPC solution shifted forward by
    // one stage.  The new tail is neutral: zero longitudinal acceleration
    // (constant current speed) plus the global-forward steering correction.
    // The first solve, or any solve after an unusable result, falls back to the
    // original neutral initialization.
    std::vector<double> decision = warm_start_decision(ego);
    const unsigned variable_count = static_cast<unsigned>(decision.size());
    std::vector<double> lower_bounds(variable_count);
    std::vector<double> upper_bounds(variable_count);
    for (int block = 0; block < config_.mpc.control_blocks; ++block) {
        const std::size_t acceleration_index = static_cast<std::size_t>(2 * block);
        const std::size_t steering_index = acceleration_index + 1;
        lower_bounds[acceleration_index] = config_.vehicle.accel_min_mps2;
        upper_bounds[acceleration_index] = config_.vehicle.accel_max_mps2;
        lower_bounds[steering_index] = -config_.vehicle.steering_max_rad;
        upper_bounds[steering_index] = config_.vehicle.steering_max_rad;
        decision[acceleration_index] = clamp_value(
            decision[acceleration_index], lower_bounds[acceleration_index],
            upper_bounds[acceleration_index]);
        decision[steering_index] = clamp_value(
            decision[steering_index], lower_bounds[steering_index],
            upper_bounds[steering_index]);
    }

    Evaluation initial = evaluate(
        decision, ego, passenger_states, current_npcs, npc_predictions);
    SolverContext context(
        this, &ego, &passenger_states, &current_npcs, &npc_predictions,
        lower_bounds, upper_bounds);

    nlopt_opt optimizer = nlopt_create(NLOPT_LD_SLSQP, variable_count);
    nlopt_result result = NLOPT_FAILURE;
    double objective_value = initial.objective.total();
    if (optimizer != nullptr) {
        result = nlopt_set_lower_bounds(optimizer, lower_bounds.data());
        if (result >= 0) result = nlopt_set_upper_bounds(optimizer, upper_bounds.data());
        if (result >= 0) result = nlopt_set_min_objective(
            optimizer, &MPCController::nlopt_objective, &context);

        const unsigned constraint_count =
            static_cast<unsigned>(initial.margins.size());
        std::vector<double> constraint_tolerances(
            constraint_count, config_.mpc.solver_constraint_tolerance);
        if (result >= 0 && constraint_count > 0) {
            result = nlopt_add_inequality_mconstraint(
                optimizer, constraint_count, &MPCController::nlopt_constraints,
                &context, constraint_tolerances.data());
        }
        if (result >= 0) result = nlopt_set_ftol_rel(optimizer, config_.mpc.solver_ftol);
        if (result >= 0) result = nlopt_set_xtol_rel(optimizer, config_.mpc.solver_ftol);
        if (result >= 0) result = nlopt_set_maxeval(
            optimizer, config_.mpc.max_solver_evaluations);
        if (result >= 0) {
            result = nlopt_optimize(optimizer, decision.data(), &objective_value);
        }
        nlopt_destroy(optimizer);
    }

    Evaluation best = evaluate(
        decision, ego, passenger_states, current_npcs, npc_predictions);
    const double minimum_margin = best.margins.empty()
        ? kInf : *std::min_element(best.margins.begin(), best.margins.end());
    const bool usable = minimum_margin >= -config_.mpc.feasibility_tolerance &&
        std::isfinite(best.objective.total()) && !best.controls.empty();

    if (usable) {
        previous_optimal_decision_ = decision;
        std::ostringstream message;
        message << "NLopt SLSQP: " << nlopt_result_name(result);
        return MPCResult{best.controls.front(), true, false,
                         message.str(), best.objective, best.states,
                         best.misc, minimum_margin};
    }

    // Do not carry an unusable solution into the next MPC solve.
    previous_optimal_decision_.clear();

    // Preserve the existing neutral numerical fallback unchanged.
    std::vector<double> fallback_decision = initial_decision(ego);
    Evaluation fallback = evaluate(
        fallback_decision, ego, passenger_states, current_npcs, npc_predictions);
    const double fallback_margin = fallback.margins.empty()
        ? kInf : *std::min_element(fallback.margins.begin(), fallback.margins.end());
    std::ostringstream message;
    message << "NLopt SLSQP unusable (" << nlopt_result_name(result)
            << "); neutral global-forward fallback";
    return MPCResult{fallback.controls.front(), false, true,
                     message.str(), fallback.objective, fallback.states,
                     fallback.misc, fallback_margin};
}

SafetySupervisor::SafetySupervisor(const Config& config,
                                   const BicycleModel& vehicle_model)
    : config_(config), vehicle_model_(vehicle_model) {}

std::pair<double, double> SafetySupervisor::minimum_2d_ttc_forward_gap(
    const VehicleState& ego, const std::vector<NPCVehicle>& npcs) const {
    return thesis_sim::minimum_2d_ttc_forward_gap(
        ego, npcs, config_.road, config_.vehicle, config_.safety);
}

VehicleControl SafetySupervisor::safe_control(
    const VehicleState& ego,
    const VehicleControl& proposed,
    const std::vector<NPCVehicle>& current_npcs,
    const std::vector<std::vector<NPCVehicle>>& npc_predictions,
    std::string* detail) const {
    // Deliberately small, deterministic receding-horizon safety controller.
    // Each candidate holds one acceleration and one steering request constant
    // over a short horizon. Safety (no body overlap, no road-boundary crossing)
    // is a hard feasibility test; among feasible candidates we minimize equal,
    // normalized deviations from the speed and heading present when override
    // is invoked. No state is retained between simulation frames.
    struct CandidateEvaluation {
        VehicleControl control;
        bool safe{true};
        double score{0.0};
        double first_violation_s{kInf};
    };

    const double horizon = std::max(config_.simulation.dt_s, config_.safety.override_horizon_s);
    // Use the same 0.25 s segment resolution and the same conservative
    // orientation-aware ellipse as the normal planner. There is deliberately
    // no finer hidden safety sampling.
    const int steps = std::max(1, static_cast<int>(std::ceil(
        horizon / std::max(1e-6, config_.mpc.dt_s) - 1e-12)));
    const double h = horizon / steps;
    const double speed_scale = std::max(1.0, config_.vehicle.speed_max_mps);
    const double yaw_scale = std::max(0.1, config_.mpc.max_abs_yaw_rad);

    // NPC motion is independent of candidate control, so compute the short
    // 0.25 s-stage rollout once and reuse it for every candidate.
    std::vector<std::vector<NPCVehicle>> npc_samples;
    npc_samples.reserve(static_cast<std::size_t>(steps));
    for (int step = 1; step <= steps; ++step) {
        npc_samples.push_back(prediction_at_time(
            current_npcs, npc_predictions, step * h, config_.mpc.dt_s));
    }

    auto evaluate_candidate = [&](VehicleControl control) {
        CandidateEvaluation evaluation;
        control.accel_mps2 = clamp_value(
            control.accel_mps2, config_.vehicle.accel_min_mps2, config_.vehicle.accel_max_mps2);
        control.steering_rad = clamp_value(
            control.steering_rad, -config_.vehicle.steering_max_rad, config_.vehicle.steering_max_rad);
        evaluation.control = control;
        VehicleState state = ego;
        std::vector<NPCVehicle> segment_start_npcs = current_npcs;
        double previous_steering = ego.steering_rad;
        int evaluated_steps = 0;
        for (int step = 1; step <= steps; ++step) {
            const VehicleState segment_start_state = state;
            const auto [next_state, motion] = vehicle_model_.step(
                state, control, h, previous_steering);
            (void)motion;
            state = next_state;
            previous_steering = state.steering_rad;
            const double t = step * h;
            const auto& segment_end_npcs =
                npc_samples.at(static_cast<std::size_t>(step - 1));
            const auto risk = conservative_segment_risk(
                segment_start_state, state, segment_start_npcs, segment_end_npcs,
                h, config_);

            const double dv = (state.speed_mps - ego.speed_mps) / speed_scale;
            const double dpsi = wrap_angle(state.yaw_rad - ego.yaw_rad) / yaw_scale;
            evaluation.score += dv * dv + dpsi * dpsi;
            ++evaluated_steps;

            const bool collision_risk = !risk.envelope_conflict_npc_ids.empty();
            const bool outside_road = risk.minimum_road_margin_m < 0.0;
            if (collision_risk || outside_road) {
                evaluation.safe = false;
                evaluation.first_violation_s = t;
                break;
            }
            segment_start_npcs = segment_end_npcs;
        }
        evaluation.score /= static_cast<double>(std::max(1, evaluated_steps));
        return evaluation;
    };

    auto add_unique = [](std::vector<double>& values, double value) {
        for (double existing : values) {
            if (std::abs(existing - value) < 1e-9) return;
        }
        values.push_back(value);
    };

    std::vector<double> accelerations;
    for (double value : {0.0, -1.0, -2.0, -3.0,
                         config_.vehicle.accel_min_mps2, 1.0,
                         config_.vehicle.accel_max_mps2, proposed.accel_mps2}) {
        add_unique(accelerations, clamp_value(
            value, config_.vehicle.accel_min_mps2, config_.vehicle.accel_max_mps2));
    }

    std::vector<double> steerings;
    add_unique(steerings, proposed.steering_rad);
    add_unique(steerings, ego.steering_rad);
    add_unique(steerings, 0.0);
    constexpr int kHalfSteeringGrid = 6;  // 13 uniform points across full steering range.
    for (int i = -kHalfSteeringGrid; i <= kHalfSteeringGrid; ++i) {
        add_unique(steerings,
            config_.vehicle.steering_max_rad * static_cast<double>(i) / kHalfSteeringGrid);
    }

    std::optional<CandidateEvaluation> best_safe;
    std::optional<CandidateEvaluation> best_effort;
    int candidate_count = 0;
    for (double acceleration : accelerations) {
        for (double steering : steerings) {
            ++candidate_count;
            auto candidate = evaluate_candidate(VehicleControl{acceleration, steering});
            if (candidate.safe) {
                if (!best_safe || candidate.score < best_safe->score) best_safe = candidate;
            } else if (!best_effort ||
                       candidate.first_violation_s > best_effort->first_violation_s + 1e-12 ||
                       (std::abs(candidate.first_violation_s - best_effort->first_violation_s) <= 1e-12 &&
                        candidate.score < best_effort->score)) {
                best_effort = candidate;
            }
        }
    }

    const CandidateEvaluation chosen = best_safe ? *best_safe : *best_effort;
    if (detail != nullptr) {
        std::ostringstream out;
        if (best_safe) out << "safe candidate";
        else out << "NO FEASIBLE CANDIDATE; best-effort";
        out << " a=" << std::fixed << std::setprecision(2) << chosen.control.accel_mps2
            << " delta=" << chosen.control.steering_rad
            << " candidates=" << candidate_count
            << " horizon=" << horizon << "s";
        *detail = out.str();
    }
    return chosen.control;
}

SafetyResult SafetySupervisor::apply(
    const VehicleState& ego, const VehicleControl& proposed,
    const std::vector<NPCVehicle>& current_npcs,
    const std::vector<VehicleState>& proposed_trajectory,
    const std::vector<std::vector<NPCVehicle>>& npc_predictions) const {
    if (!config_.safety.enabled) return SafetyResult{proposed, false, "disabled", kInf};

    const auto [minimum_ttc, minimum_gap] = minimum_2d_ttc_forward_gap(ego, current_npcs);
    (void)minimum_gap;

    // Inspect the normal MPC trajectory with exactly the same 0.25 s segment
    // model and the same conservative rotated-ellipse geometry used by the TTC
    // cost. The supervisor has no hidden finer temporal resolution.
    const int maximum_segments = std::min(
        static_cast<int>(std::min(proposed_trajectory.size(), npc_predictions.size())),
        std::max(1, static_cast<int>(std::ceil(
            config_.safety.override_horizon_s / config_.mpc.dt_s - 1e-12))));

    VehicleState segment_start_ego = ego;
    std::vector<NPCVehicle> segment_start_npcs = current_npcs;
    std::string reason;
    for (int stage = 0; stage < maximum_segments && reason.empty(); ++stage) {
        const auto& segment_end_ego = proposed_trajectory[static_cast<std::size_t>(stage)];
        const auto& segment_end_npcs = npc_predictions[static_cast<std::size_t>(stage)];
        const auto risk = conservative_segment_risk(
            segment_start_ego, segment_end_ego,
            segment_start_npcs, segment_end_npcs,
            config_.mpc.dt_s, config_);
        if (!risk.envelope_conflict_npc_ids.empty()) {
            reason = "predicted MPC-path conservative collision risk with NPCs " +
                join_ints(risk.envelope_conflict_npc_ids);
        } else if (risk.minimum_road_margin_m < 0.0) {
            reason = "predicted MPC-path road-boundary violation";
        }
        segment_start_ego = segment_end_ego;
        segment_start_npcs = segment_end_npcs;
    }

    // Defensive fallback for a missing/empty MPC prediction. Normal runs should
    // not use this branch, but it keeps the safety layer well-defined if the
    // planner ever returns no trajectory.
    if (reason.empty() && maximum_segments == 0) {
        const auto [next_ego, motion] = vehicle_model_.step(
            ego, proposed, config_.simulation.dt_s, ego.steering_rad);
        (void)motion;
        const auto next_npcs = prediction_at_time(
            current_npcs, npc_predictions, config_.simulation.dt_s, config_.mpc.dt_s);
        const auto risk = conservative_segment_risk(
            ego, next_ego, current_npcs, next_npcs,
            config_.simulation.dt_s, config_);
        if (!risk.envelope_conflict_npc_ids.empty()) {
            reason = "predicted fallback-path conservative collision risk with NPCs " +
                join_ints(risk.envelope_conflict_npc_ids);
        } else if (risk.minimum_road_margin_m < 0.0) {
            reason = "predicted fallback-path road-boundary violation";
        } else if (minimum_ttc <= config_.safety.trigger_ttc_s) {
            reason = "TTC below trigger with no MPC trajectory";
        }
    }

    if (reason.empty()) {
        return SafetyResult{proposed, false, "normal MPC path safe over override horizon", minimum_ttc};
    }

    std::string detail;
    const VehicleControl safe = safe_control(
        ego, proposed, current_npcs, npc_predictions, &detail);
    return SafetyResult{safe, true, reason + "; " + detail, minimum_ttc};
}

RunResult run_one(Config config,
                  const std::function<void(const Frame&)>& frame_callback) {
    config.validate();
    const auto defaults = PassengerModel::defaults_for(config.passenger.name);
    const double k1 = config.passenger.k1.value_or(defaults.first);
    const double t1 = config.passenger.t1_s.value_or(defaults.second);
    config.passenger.k1 = k1;
    config.passenger.t1_s = t1;

    BicycleModel vehicle_model(config.vehicle);
    TrafficModel traffic(config.road, config.traffic, config.vehicle,
                         config.simulation.ego_initial_x_m);
    std::vector<PassengerModel> passengers;
    passengers.emplace_back(config.passenger.name, k1, t1,
                            config.passenger.importance_lambda, config.svc);
    std::vector<PassengerState> passenger_states;
    VehicleState ego{
        config.simulation.ego_initial_x_m,
        config.road.lane_centers().at(static_cast<std::size_t>(config.simulation.ego_initial_lane)),
        0.0,
        config.simulation.ego_initial_speed_mps,
        0.0};
    passenger_states.push_back(passengers.front().initial_state(ego));
    MPCController controller(config, vehicle_model, passengers);
    SafetySupervisor safety(config, vehicle_model);

    RunResult result;
    result.config = config;
    Frame initial;
    initial.time_s = 0.0;
    initial.ego = ego;
    initial.npcs = traffic.vehicles();
    const auto initial_surrounding = traffic.surrounding(ego);
    initial.surrounding_npc_ids = headway_considered_vehicle_ids(
        ego, initial_surrounding, config.road, config.mpc.headway_max_distance_m);
    initial.passenger_outputs.push_back(PassengerOutput{
        passenger_states[0].misc,
        passenger_states[0].conflict_mps2,
        passenger_states[0].emotion,
        passenger_states[0].vision_mode,
        passenger_states[0].am2.z1,
        passenger_states[0].am2.z2});
    initial.minimum_npc_distance_m = minimum_body_clearance(
        ego, initial_surrounding, config.road, config.vehicle);
    result.frames.push_back(initial);
    if (frame_callback) frame_callback(result.frames.back());

    if (!config.simulation.duration_s) {
        throw std::runtime_error("C++ core requires a finite duration");
    }
    const int maximum_steps = static_cast<int>(
        std::floor(*config.simulation.duration_s / config.simulation.dt_s + 1e-9));
    for (int step_index = 0; step_index < maximum_steps; ++step_index) {
        const auto previous_surrounding = traffic.surrounding(ego);
        const auto predictions = traffic.predict(
            config.mpc.horizon_steps, config.mpc.dt_s, ego);
        const auto solve_start = std::chrono::steady_clock::now();
        const auto mpc = controller.solve(
            ego, passenger_states, previous_surrounding, predictions);
        const auto solve_end = std::chrono::steady_clock::now();
        const double solve_time = std::chrono::duration<double>(solve_end - solve_start).count();
        const auto safety_result = safety.apply(
            ego, mpc.control, previous_surrounding,
            mpc.predicted_states, predictions);
        auto [next_ego, motion] = vehicle_model.step(
            ego, safety_result.control, config.simulation.dt_s, ego.steering_rad);
        ego = next_ego;
        traffic.step(config.simulation.dt_s, ego);
        const auto all_npcs = traffic.vehicles();
        const auto current_surrounding = traffic.surrounding(ego);
        auto collisions = collision_ids(ego, current_surrounding, config);

        std::vector<PassengerOutput> passenger_outputs;
        for (std::size_t index = 0; index < passengers.size(); ++index) {
            auto [next_state, output] = passengers[index].step(
                passenger_states[index], ego, motion, config.simulation.dt_s);
            passenger_states[index] = next_state;
            passenger_outputs.push_back(output);
        }
        Frame frame;
        frame.time_s = (step_index + 1) * config.simulation.dt_s;
        frame.ego = ego;
        frame.npcs = all_npcs;
        frame.surrounding_npc_ids = headway_considered_vehicle_ids(
            ego, current_surrounding, config.road, config.mpc.headway_max_distance_m);
        frame.predicted_ego = mpc.predicted_states;
        frame.motion = motion;
        frame.passenger_outputs = passenger_outputs;
        frame.objective = mpc.objective;
        frame.mpc_success = mpc.success;
        frame.mpc_fallback = mpc.used_fallback;
        frame.safety_override = safety_result.triggered;
        frame.safety_reason = safety_result.reason;
        frame.minimum_ttc_s = safety_result.minimum_ttc_s;
        frame.mpc_constraint_margin = mpc.minimum_constraint_margin;
        frame.mpc_solve_time_s = solve_time;
        frame.minimum_npc_distance_m = minimum_body_clearance(
            ego, current_surrounding, config.road, config.vehicle);
        frame.collision = !collisions.empty();
        frame.collision_npc_ids = std::move(collisions);
        result.frames.push_back(frame);
        if (frame_callback) frame_callback(result.frames.back());
        if (result.frames.back().collision) {
            result.terminal_state = "collision";
            result.terminal_reason = "collision detected";
            break;
        }
    }
    return result;
}

}  // namespace thesis_sim
