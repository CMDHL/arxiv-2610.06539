#pragma once

#include "thesis_sim/core.hpp"

namespace thesis_sim::passenger_rules {

std::pair<double, double> alice_defaults();
std::string alice_initial_vision_mode();
std::string alice_update_vision_mode(const PassengerState& state);
double alice_emotion(const VehicleState& ego,
                     const PassengerState& state,
                     const VehicleMotion& motion);

std::pair<double, double> bob_defaults();
std::string bob_initial_vision_mode();
std::string bob_update_vision_mode(const PassengerState& state);
double bob_emotion(const VehicleState& ego,
                   const PassengerState& state,
                   const VehicleMotion& motion);

std::pair<double, double> zoey_defaults();
std::string zoey_initial_vision_mode();
std::string zoey_update_vision_mode(const PassengerState& state);
double zoey_emotion(const VehicleState& ego,
                    const PassengerState& state,
                    const VehicleMotion& motion);

}  // namespace thesis_sim::passenger_rules
