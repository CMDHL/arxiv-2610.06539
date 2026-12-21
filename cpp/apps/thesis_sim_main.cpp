#include "thesis_sim/core.hpp"

#include <filesystem>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const thesis_sim::RunOptions options = thesis_sim::parse_cli(argc, argv);
        return thesis_sim::run_cli(options, std::filesystem::absolute(argv[0]));
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
