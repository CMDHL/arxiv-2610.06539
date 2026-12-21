#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// Keep the archived implementation intact. This separate test executable
// calls the translation-unit-local sampler in the original session code.
#include "../cpp/src/session.cpp"

int main(int argc, char** argv) {
    using namespace thesis_sim;
    if (argc != 3) {
        std::cerr << "Usage: replay CONFIG METHOD < session.txt\n";
        return 2;
    }
    const auto cfg = load_config(argv[1]);
    const auto spec = preference_feature_spec(argv[2]);
    const auto dim = spec.indices.size();
    std::vector<double> initial(dim, std::log(1.0 / dim));
    std::vector<std::vector<double>> deltas;
    std::cout.precision(17);
    for (int event = 0; event < 32; ++event) {
        for (int pair = 0; pair < 8; ++pair) {
            std::vector<double> delta(dim);
            for (auto& value : delta) {
                if (!(std::cin >> value) || !std::isfinite(value)) return 2;
            }
            deltas.push_back(delta);
        }
        const auto result = sample_posterior(deltas, cfg.preference, initial, event, 0.5, spec);
        const auto& w = result.mean_weights;
        std::cout << w.speed << ' ' << w.sickness << ' ' << w.acceleration
                  << ' ' << result.acceptance_rate << '\n';
        initial = result.final_latent;
    }
    std::string extra;
    return (std::cin >> extra) ? 2 : 0;
}
