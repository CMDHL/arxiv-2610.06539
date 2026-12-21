#include "thesis_sim/passenger_rules.hpp"

#include <cmath>

namespace thesis_sim::passenger_rules {

std::pair<double, double> alice_defaults() {
    return {10.8, 27.2};
}

std::string alice_initial_vision_mode() {
    return "internal";
}

std::string alice_update_vision_mode(const PassengerState&) {
    return "internal";
}

double alice_emotion(const VehicleState& ego,
                     const PassengerState&,
                     const VehicleMotion&) {
    return std::abs(ego.speed_mps);
}

}  // namespace thesis_sim::passenger_rules
