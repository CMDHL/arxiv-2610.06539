#include "thesis_sim/core.hpp"
#include "thesis_sim/passenger_rules.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

int main() {
    const auto alice = thesis_sim::PassengerModel::defaults_for("Alice");
    const auto bob = thesis_sim::PassengerModel::defaults_for("Bob");
    const auto zoey = thesis_sim::PassengerModel::defaults_for("Zoey");
    assert(alice.first > 0.0 && alice.second > 0.0);
    assert(bob.first == 41.5 && bob.second == 58.4);
    assert(zoey.first == 9.5 && zoey.second == 86.2);

    thesis_sim::PassengerState zoey_state;
    thesis_sim::VehicleState zoey_ego;
    zoey_ego.speed_mps = 17.0;
    zoey_state.misc = 0.99;
    assert(thesis_sim::passenger_rules::zoey_update_vision_mode(zoey_state) == "internal");
    assert(std::abs(thesis_sim::passenger_rules::zoey_emotion(
        zoey_ego, zoey_state, thesis_sim::VehicleMotion{}) - 17.0 / 25.0) < 1e-12);
    zoey_state.misc = 1.0;
    assert(thesis_sim::passenger_rules::zoey_update_vision_mode(zoey_state) == "external");
    assert(std::abs(thesis_sim::passenger_rules::zoey_emotion(
        zoey_ego, zoey_state, thesis_sim::VehicleMotion{}) + 1000.0) < 1e-12);
    zoey_state.misc = 2.0;
    assert(thesis_sim::passenger_rules::zoey_update_vision_mode(zoey_state) == "closed");
    assert(std::abs(thesis_sim::passenger_rules::zoey_emotion(
        zoey_ego, zoey_state, thesis_sim::VehicleMotion{}) + 2000.0) < 1e-12);
    zoey_state.misc = 10.0;
    assert(std::abs(thesis_sim::passenger_rules::zoey_emotion(
        zoey_ego, zoey_state, thesis_sim::VehicleMotion{}) + 10000.0) < 1e-12);
    assert(thesis_sim::safe_folder_name("A/B") == "A_B");

    // MISC cost is almost flat below the pre-discomfort warning region,
    // rises smoothly and sharply from M=0.75 to M=1, and then keeps a
    // monotone severity tail up to MISC 10.
    assert(std::abs(thesis_sim::normalized_misc_penalty(0.0) - 0.0) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(0.5) - 0.0125) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(0.75) - 0.01875) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(1.0) - 0.775) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(5.0) - 0.875) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(10.0) - 1.0) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(-1.0) - 0.0) < 1e-12);
    assert(std::abs(thesis_sim::normalized_misc_penalty(11.0) - 1.0) < 1e-12);

    // TTC cost uses the exact 2-D TTC definition shared with the safety
    // supervisor, but a 5 s soft reference horizon.
    assert(std::abs(thesis_sim::normalized_ttc_penalty(thesis_sim::kInf, 5.0)) < 1e-12);
    assert(std::abs(thesis_sim::normalized_ttc_penalty(5.0, 5.0)) < 1e-12);
    assert(std::abs(thesis_sim::normalized_ttc_penalty(2.5, 5.0) - 0.25) < 1e-12);
    assert(std::abs(thesis_sim::normalized_ttc_penalty(1.5, 5.0) - 0.49) < 1e-12);
    assert(std::abs(thesis_sim::normalized_ttc_penalty(0.0, 5.0) - 1.0) < 1e-12);

    thesis_sim::RoadConfig ttc_road;
    thesis_sim::VehicleConfig ttc_vehicle;
    thesis_sim::SafetyConfig ttc_safety;
    thesis_sim::VehicleState ttc_ego;
    ttc_ego.x_m = 0.0;
    ttc_ego.y_m = 0.0;
    ttc_ego.speed_mps = 20.0;
    thesis_sim::NPCVehicle ttc_front{1, 1, 24.7};
    ttc_front.speed_mps = 10.0;
    std::vector<thesis_sim::NPCVehicle> ttc_npcs{ttc_front};
    const auto ttc_pair = thesis_sim::minimum_2d_ttc_forward_gap(
        ttc_ego, ttc_npcs, ttc_road, ttc_vehicle, ttc_safety);
    // The conservative pairwise ellipse fully contains the aligned rectangle
    // collision region, so it reports the conflict earlier than the exact
    // rectangle-contact TTC (2.0 s here), never later.
    const double expected_conservative_ttc =
        (24.7 - std::sqrt(2.0) * 4.7) / 10.0;
    assert(std::abs(ttc_pair.first - expected_conservative_ttc) < 1e-12);
    assert(ttc_pair.first < 2.0);
    assert(std::abs(ttc_pair.second - 20.0) < 1e-12);

    // Reported body clearance is physical oriented-rectangle clearance, not
    // center-to-center distance. Two 4.7 m road-aligned cars 10 m apart have
    // 5.3 m body clearance, and overlap reports exactly zero.
    thesis_sim::NPCVehicle clearance_npc{9, 1, 10.0};
    const double clearance = thesis_sim::minimum_body_clearance(
        ttc_ego, std::vector<thesis_sim::NPCVehicle>{clearance_npc},
        ttc_road, ttc_vehicle);
    assert(std::abs(clearance - 5.3) < 1e-12);
    clearance_npc.x_m = 4.0;
    assert(std::abs(thesis_sim::minimum_body_clearance(
        ttc_ego, std::vector<thesis_sim::NPCVehicle>{clearance_npc},
        ttc_road, ttc_vehicle)) < 1e-12);

    // The emergency bumper gap is measured in an ego-heading forward corridor,
    // not by global x plus lane overlap.  Here the NPC is close in global x and
    // would have triggered the legacy check, but the yawed ego is aiming past it.
    thesis_sim::VehicleState corridor_ego;
    corridor_ego.x_m = 0.0;
    corridor_ego.y_m = 1.8;
    corridor_ego.yaw_rad = 0.4;
    corridor_ego.speed_mps = 0.0;
    thesis_sim::NPCVehicle corridor_npc{4, 1, 5.0};
    corridor_npc.speed_mps = 0.0;
    const auto corridor_clear = thesis_sim::minimum_2d_ttc_forward_gap(
        corridor_ego, std::vector<thesis_sim::NPCVehicle>{corridor_npc},
        ttc_road, ttc_vehicle, ttc_safety);
    assert(!std::isfinite(corridor_clear.second));

    // If a road-aligned NPC actually overlaps the ego-heading corridor, the
    // forward projected bumper clearance remains finite.
    corridor_ego.y_m = 0.0;
    corridor_ego.yaw_rad = 0.2;
    corridor_npc.x_m = 10.0;
    const auto corridor_blocked = thesis_sim::minimum_2d_ttc_forward_gap(
        corridor_ego, std::vector<thesis_sim::NPCVehicle>{corridor_npc},
        ttc_road, ttc_vehicle, ttc_safety);
    assert(std::isfinite(corridor_blocked.second));
    assert(corridor_blocked.second > 0.0);

    // 2-D TTC must detect a side collision caused by ego lateral motion even
    // when there is no longitudinal closing conflict.
    thesis_sim::VehicleState side_ego;
    side_ego.x_m = 0.0;
    side_ego.y_m = 0.0;
    side_ego.speed_mps = 10.0;
    side_ego.steering_rad = 0.34;
    thesis_sim::NPCVehicle side_npc{2, 2, 0.0};
    side_npc.speed_mps = 10.0;
    const auto side_ttc = thesis_sim::minimum_2d_ttc_forward_gap(
        side_ego, std::vector<thesis_sim::NPCVehicle>{side_npc},
        ttc_road, ttc_vehicle, ttc_safety);
    assert(std::isfinite(side_ttc.first));
    assert(side_ttc.first > 0.0 && side_ttc.first < 2.0);

    // Steering away from the same adjacent NPC should remove that predicted
    // collision under the constant-velocity TTC extrapolation.
    side_ego.steering_rad = -0.34;
    const auto side_away_ttc = thesis_sim::minimum_2d_ttc_forward_gap(
        side_ego, std::vector<thesis_sim::NPCVehicle>{side_npc},
        ttc_road, ttc_vehicle, ttc_safety);
    assert(!std::isfinite(side_away_ttc.first));

    // Rear-end approach is also represented: a faster rear NPC has finite TTC.
    thesis_sim::VehicleState rear_ego;
    rear_ego.x_m = 0.0;
    rear_ego.y_m = 0.0;
    rear_ego.speed_mps = 10.0;
    thesis_sim::NPCVehicle rear_npc{3, 1, -10.0};
    rear_npc.speed_mps = 20.0;
    const auto rear_ttc = thesis_sim::minimum_2d_ttc_forward_gap(
        rear_ego, std::vector<thesis_sim::NPCVehicle>{rear_npc},
        ttc_road, ttc_vehicle, ttc_safety);
    assert(std::isfinite(rear_ttc.first));
    assert(rear_ttc.first > 0.0 && rear_ttc.first < 1.0);

    // Headway uses longitudinal separation for proximity and lateral
    // separation only as a smooth relevance weight. It considers up to 100 m
    // ahead and 20 m behind, retaining at most four cars by true center distance.
    thesis_sim::RoadConfig headway_road;
    thesis_sim::VehicleState headway_ego;
    headway_ego.x_m = 0.0;
    headway_ego.y_m = 0.0;
    std::vector<thesis_sim::NPCVehicle> near_center{{1, 1, 10.0}};
    std::vector<thesis_sim::NPCVehicle> far_center{{1, 1, 50.0}};
    std::vector<thesis_sim::NPCVehicle> out_of_range{{1, 1, 100.0}};
    const double near_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, near_center, headway_road, 100.0);
    const double far_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, far_center, headway_road, 100.0);
    const double ignored_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, out_of_range, headway_road, 100.0);
    assert(near_penalty > far_penalty);
    assert(far_penalty > 0.0);
    assert(std::abs(ignored_penalty) < 1e-12);
    assert(near_penalty <= 1.0);

    // Rear vehicles are considered only within 20 m and use the same (1-x)^2
    // shape over that shorter rear range.
    std::vector<thesis_sim::NPCVehicle> rear_at_10m{{1, 1, -10.0}};
    std::vector<thesis_sim::NPCVehicle> rear_at_20m{{1, 1, -20.0}};
    const double rear_10m_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, rear_at_10m, headway_road, 100.0);
    const double rear_20m_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, rear_at_20m, headway_road, 100.0);
    assert(std::abs(rear_10m_penalty - 0.25) < 1e-12);
    assert(std::abs(rear_20m_penalty) < 1e-12);

    // Same rear separation in an adjacent lane keeps the Gaussian
    // lateral relevance scaling exp(-0.5 (dy/W)^2).
    std::vector<thesis_sim::NPCVehicle> adjacent_rear_at_10m{{1, 0, -10.0}};
    const double adjacent_rear_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, adjacent_rear_at_10m, headway_road, 100.0);
    assert(std::abs(adjacent_rear_penalty - rear_10m_penalty * std::exp(-0.5)) < 1e-12);

    // Same longitudinal headway in the adjacent lane is down-weighted by
    // exp(-0.5 (dy/W)^2). With dy equal to one lane width, relevance is exp(-0.5).
    std::vector<thesis_sim::NPCVehicle> adjacent_at_10m{{1, 0, 10.0}};
    const double adjacent_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, adjacent_at_10m, headway_road, 100.0);
    assert(std::abs(adjacent_penalty - near_penalty * std::exp(-0.5)) < 1e-12);

    // Moving ego laterally toward that adjacent lane increases that vehicle's
    // relevance continuously without changing its longitudinal headway.
    thesis_sim::VehicleState shifted_ego = headway_ego;
    shifted_ego.y_m = -0.5 * headway_road.lane_width_m;
    const double shifted_penalty = thesis_sim::normalized_headway_penalty(
        shifted_ego, adjacent_at_10m, headway_road, 100.0);
    assert(shifted_penalty > adjacent_penalty);
    assert(shifted_penalty < near_penalty);

    // Regression: the (1-dx/D)^2 shape changes more rapidly near the ego
    // than near the cutoff, where the penalty should flatten toward zero.
    std::vector<thesis_sim::NPCVehicle> at_20m{{1, 1, 20.0}};
    std::vector<thesis_sim::NPCVehicle> at_40m{{1, 1, 40.0}};
    const double penalty_20m = thesis_sim::normalized_headway_penalty(
        headway_ego, at_20m, headway_road, 100.0);
    const double penalty_40m = thesis_sim::normalized_headway_penalty(
        headway_ego, at_40m, headway_road, 100.0);
    assert((near_penalty - penalty_20m) > (penalty_40m - far_penalty));

    std::vector<thesis_sim::NPCVehicle> two_front{
        {1, 1, 10.0},
        {2, 1, 30.0},
    };
    const double two_front_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, two_front, headway_road, 100.0);
    const double expected_two_front =
        std::pow(1.0 - 10.0 / 100.0, 2.0) +
        std::pow(1.0 - 30.0 / 100.0, 2.0);
    assert(std::abs(two_front_penalty - expected_two_front) < 1e-12);
    assert(two_front_penalty > 1.0);  // direct sum: no fixed /4 normalization

    // Regression: adding a second, very distant but still eligible front car
    // must not reduce the penalty from an existing near car.
    std::vector<thesis_sim::NPCVehicle> near_plus_far{
        {1, 1, 10.0}, {2, 1, 99.0},
    };
    const double near_plus_far_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, near_plus_far, headway_road, 100.0);
    assert(near_plus_far_penalty >= near_penalty);

    // Five eligible cars: only the four closest may affect the result.
    std::vector<thesis_sim::NPCVehicle> five_front{
        {1, 1, 10.0}, {2, 0, 20.0}, {3, 2, 25.0}, {4, 1, 30.0}, {5, 1, 55.0},
    };
    const double five_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, five_front, headway_road, 100.0);
    five_front.pop_back();
    const double closest_four_penalty = thesis_sim::normalized_headway_penalty(
        headway_ego, five_front, headway_road, 100.0);
    assert(std::abs(five_penalty - closest_four_penalty) < 1e-12);


    // Selection must use unweighted real center distance, not |dx| or headway cost.
    // Vehicle 5 has smaller |dx| than vehicle 4 but is two lanes away, so vehicle 4
    // is geometrically closer and must be kept in the top four.
    std::vector<thesis_sim::NPCVehicle> selection_geometry{
        {1, 1, 5.0},
        {2, 1, 6.0},
        {3, 1, 7.0},
        {4, 1, 8.0},
        {5, 0, 7.9},
    };
    const auto selected_geometry_ids = thesis_sim::headway_considered_vehicle_ids(
        headway_ego, selection_geometry, headway_road, 100.0);
    assert(selected_geometry_ids.size() == 4);
    assert(std::find(selected_geometry_ids.begin(), selected_geometry_ids.end(), 4)
           != selected_geometry_ids.end());
    assert(std::find(selected_geometry_ids.begin(), selected_geometry_ids.end(), 5)
           == selected_geometry_ids.end());

    // The safety supervisor is stateless and checks the proposed MPC path over
    // its short horizon. Construct a straight proposed path that would overlap
    // a stationary front vehicle; the selected constant-control candidate must
    // avoid physical overlap over the same 1.5 s rollout.
    thesis_sim::Config safety_config;
    safety_config.safety.override_horizon_s = 1.5;
    thesis_sim::BicycleModel safety_model(safety_config.vehicle);
    thesis_sim::SafetySupervisor supervisor(safety_config, safety_model);
    thesis_sim::VehicleState safety_ego{0.0, 0.0, 0.0, 10.0, 0.0};
    thesis_sim::NPCVehicle safety_front{10, 1, 18.0};
    safety_front.speed_mps = 0.0;
    std::vector<thesis_sim::NPCVehicle> safety_current{safety_front};
    std::vector<thesis_sim::VehicleState> unsafe_path;
    std::vector<std::vector<thesis_sim::NPCVehicle>> safety_predictions;
    for (int k = 1; k <= 6; ++k) {
        unsafe_path.push_back(thesis_sim::VehicleState{
            2.5 * k, 0.0, 0.0, 10.0, 0.0});
        safety_predictions.push_back(safety_current);
    }
    const auto supervised = supervisor.apply(
        safety_ego, thesis_sim::VehicleControl{0.0, 0.0}, safety_current,
        unsafe_path, safety_predictions);
    assert(supervised.triggered);
    thesis_sim::VehicleState safety_state = safety_ego;
    for (int k = 1; k <= 30; ++k) {
        safety_state = safety_model.step(
            safety_state, supervised.control, 0.05, safety_state.steering_rad).first;
        const double c = thesis_sim::minimum_body_clearance(
            safety_state, safety_current, safety_config.road, safety_config.vehicle);
        assert(c > 0.0);
    }

    // Regression: the safety supervisor must obey the same configured ego-center
    // lateral bounds as the normal MPC.  The physical road is wider than +/-3.6 m,
    // so a road-edge-only check would incorrectly allow this proposed path.
    thesis_sim::VehicleState boundary_ego{0.0, 3.55, 0.0, 10.0, 0.0};
    std::vector<thesis_sim::VehicleState> boundary_path;
    std::vector<std::vector<thesis_sim::NPCVehicle>> empty_predictions;
    for (int k = 1; k <= 6; ++k) {
        boundary_path.push_back(thesis_sim::VehicleState{
            2.5 * k, 3.55 + 0.03 * k, 0.0, 10.0, 0.0});
        empty_predictions.push_back({});
    }
    const auto boundary_supervised = supervisor.apply(
        boundary_ego, thesis_sim::VehicleControl{0.0, 0.10}, {},
        boundary_path, empty_predictions);
    assert(boundary_supervised.triggered);
    thesis_sim::VehicleState boundary_state = boundary_ego;
    for (int k = 1; k <= 6; ++k) {
        boundary_state = safety_model.step(
            boundary_state, boundary_supervised.control, 0.25, boundary_state.steering_rad).first;
        assert(boundary_state.y_m <=
            safety_config.road.effective_ego_center_y_max(safety_config.vehicle.width_m) + 1e-9);
        assert(boundary_state.y_m >=
            safety_config.road.effective_ego_center_y_min(safety_config.vehicle.width_m) - 1e-9);
    }

    // Force an infeasible MPC problem and verify that numerical fallback is
    // neutral: maintain speed and steer toward the global +x direction.
    thesis_sim::Config config;
    config.mpc.method_weights = {
        {"v", {1.0, 0.0, 0.0, 0.0}},
        {"va", {0.5, 0.0, 0.5, 0.0}},
        {"vm", {0.5, 0.5, 0.0, 0.0}},
        {"vam", {0.25, 0.25, 0.25, 0.25}},
    };
    config.mpc.max_abs_yaw_rad = -0.1;  // impossible margin: force fallback
    thesis_sim::BicycleModel vehicle_model(config.vehicle);
    std::vector<thesis_sim::PassengerModel> passengers;
    passengers.emplace_back("Bob", bob.first, bob.second, 1.0, config.svc);
    thesis_sim::MPCController controller(config, vehicle_model, passengers);
    thesis_sim::VehicleState ego{0.0, 0.0, 0.2, 16.0, 0.0};
    std::vector<thesis_sim::PassengerState> passenger_states{
        passengers.front().initial_state(ego),
    };
    const auto result = controller.solve(ego, passenger_states, {}, {});
    assert(result.used_fallback);
    assert(std::abs(result.control.accel_mps2) < 1e-12);
    assert(result.control.steering_rad < 0.0);

    const auto make_preference_run = [](const thesis_sim::Config& cfg,
                                        double speed, double misc,
                                        double accel, double emotion) {
        thesis_sim::RunResult run;
        run.config = cfg;
        thesis_sim::Frame initial;
        initial.time_s = 0.0;
        initial.ego.speed_mps = speed;
        initial.passenger_outputs.push_back(thesis_sim::PassengerOutput{misc, 0.0, emotion});
        thesis_sim::Frame executed = initial;
        executed.time_s = cfg.simulation.dt_s;
        executed.motion.longitudinal_accel_mps2 = accel;
        executed.minimum_ttc_s = thesis_sim::kInf;
        run.frames = {initial, executed};
        return run;
    };

    const auto test_two_feature_preference = [&](const std::string& method) {
        thesis_sim::Config pref_config;
        pref_config.passenger.name = "Alice";
        pref_config.simulation.duration_s = 0.25;
        pref_config.simulation.experiment_root = "experiments";
        pref_config.mpc.method = method;
        pref_config.mpc.method_weights = {
            {"v", {1.0, 0.0, 0.0, 0.0}},
            {"va", {0.25, 0.0, 0.25, 0.5}},
            {"vm", {0.25, 0.25, 0.0, 0.5}},
            {"vam", {1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5}},
        };
        pref_config.preference.methods = {"vam", "va", "vm"};
        pref_config.preference.update_interval_trajectories = 2;
        pref_config.preference.informative_weight_samples = 32;
        pref_config.preference.mcmc_chains = 2;
        pref_config.preference.mcmc_burn_in = 20;
        pref_config.preference.mcmc_samples = 40;
        pref_config.preference.mcmc_thin = 1;
        pref_config.preference.proposal_std = 0.3;

        const auto root = std::filesystem::temp_directory_path() /
            ("thesis_pref_ablation_" + method);
        std::filesystem::remove_all(root);
        thesis_sim::SessionManager session(
            root, pref_config, "Alice", method + "_test", false, std::nullopt, std::nullopt);

        auto first_config = session.config_for_next_run();
        const auto first = make_preference_run(first_config, 12.0, 0.8, 0.0, 12.0);
        const auto outcome1 = session.commit_trajectory(first, root / "run_a", true);
        assert(!outcome1.applied);

        auto second_config = session.config_for_next_run();
        const auto second = make_preference_run(second_config, 21.0, 0.2, 1.0, 21.0);
        const auto outcome2 = session.commit_trajectory(second, root / "run_b", true);
        assert(outcome2.applied);

        const auto learned_config = session.config_for_next_run();
        const auto weights = learned_config.mpc.active_weights();
        assert(std::abs(weights.ttc - 0.5) < 1e-12);
        assert(std::abs(weights.speed + weights.sickness + weights.acceleration - 0.5) < 1e-12);
        if (method == "va") assert(std::abs(weights.sickness) < 1e-12);
        if (method == "vm") assert(std::abs(weights.acceleration) < 1e-12);

        const auto state = thesis_sim::read_json(
            session.session_root() / pref_config.preference.session_state_filename);
        assert(state.is_object());
        const auto& object = state.as_object();
        assert(object.at("preference_method").as_string() == method);
        assert(object.at("learnable_weight_names").as_array().size() == 2);
        const auto& posterior = object.at("posterior_comparisons").as_array();
        assert(!posterior.empty());
        assert(posterior.front().as_object().at("delta_reward_features").as_array().size() == 2);
        std::filesystem::remove_all(root);
    };

    test_two_feature_preference("va");
    test_two_feature_preference("vm");

    std::cout << "C++ core smoke test passed\n";
    return 0;
}
