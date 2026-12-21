#include "thesis_sim/passenger_rules.hpp"

#include <cmath>

namespace thesis_sim::passenger_rules {
namespace {
constexpr double kSpeedGain = 1.0;
constexpr double kLongitudinalAccelerationPenalty = 2.0;
constexpr double kLateralAccelerationPenalty = 3.0;
constexpr double kMiscPenalty = 4.0;
constexpr double kLookOutsideMiscThreshold = 0.8;
constexpr double kEyesClosedMiscThreshold = 2.0;
}  // namespace

std::pair<double, double> bob_defaults() {
    // Bob's default AM2 parameters. A session may override either value.
    return {41.5, 58.4};
}

std::string bob_initial_vision_mode() {
    return "internal";
}

std::string bob_update_vision_mode(const PassengerState& state) {
    if (state.misc >= kEyesClosedMiscThreshold) return "closed";
    if (state.misc >= kLookOutsideMiscThreshold) return "external";
    return "internal";
}

double bob_emotion(const VehicleState& ego,
                   const PassengerState& state,
                   const VehicleMotion& motion) {
    return kSpeedGain * std::abs(ego.speed_mps)
        - kLongitudinalAccelerationPenalty * std::abs(motion.longitudinal_accel_mps2)
        - kLateralAccelerationPenalty * std::abs(motion.lateral_accel_mps2)
        - kMiscPenalty * state.misc;
}

}  // namespace thesis_sim::passenger_rules
