#include "thesis_sim/passenger_rules.hpp"

#include <algorithm>
#include <cmath>

namespace thesis_sim::passenger_rules {
namespace {
constexpr double kLookOutsideMiscThreshold = 1.0;
constexpr double kEyesClosedMiscThreshold = 2.0;
constexpr double kPositiveEmotionSpeedScaleMps = 25.0;
constexpr double kNegativeEmotionMiscScale = 1000.0;
}  // namespace

std::pair<double, double> zoey_defaults() {
    // Zoey's default AM2 parameters. A session may override either value.
    return {9.5, 86.2};
}

std::string zoey_initial_vision_mode() {
    return "internal";
}

std::string zoey_update_vision_mode(const PassengerState& state) {
    if (state.misc >= kEyesClosedMiscThreshold) return "closed";
    if (state.misc >= kLookOutsideMiscThreshold) return "external";
    return "internal";
}

double zoey_emotion(const VehicleState& ego,
                    const PassengerState& state,
                    const VehicleMotion&) {
    if (state.misc < kLookOutsideMiscThreshold) {
        return std::clamp(std::abs(ego.speed_mps) / kPositiveEmotionSpeedScaleMps, 0.0, 1.0);
    }
    return -kNegativeEmotionMiscScale * std::clamp(state.misc, 1.0, 10.0);
}

}  // namespace thesis_sim::passenger_rules
