#include "thesis_sim/core.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace thesis_sim {

std::string now_iso8601() {
    const auto now = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    std::ostringstream out;
    out << std::put_time(&local, "%Y-%m-%dT%H:%M:%S")
        << '.' << std::setw(3) << std::setfill('0') << milliseconds.count();
    return out.str();
}

std::string timestamp_folder_name() {
    const auto now = std::chrono::system_clock::now();
    const auto time = std::chrono::system_clock::to_time_t(now);
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    std::ostringstream out;
    out << std::put_time(&local, "%Y-%m-%d_%H-%M-%S-")
        << std::setw(3) << std::setfill('0') << milliseconds.count();
    return out.str();
}

std::string safe_folder_name(const std::string& value, const std::string& fallback) {
    std::string output;
    output.reserve(value.size());
    bool previous_space = false;
    for (unsigned char c : value) {
        if (c < 32 || c == '/' || c == '\\') {
            if (!output.empty() && output.back() != '_') output.push_back('_');
            previous_space = false;
        } else if (std::isspace(c)) {
            if (!previous_space && !output.empty()) output.push_back(' ');
            previous_space = true;
        } else {
            output.push_back(static_cast<char>(c));
            previous_space = false;
        }
    }
    while (!output.empty() && (output.front() == ' ' || output.front() == '.')) output.erase(output.begin());
    while (!output.empty() && (output.back() == ' ' || output.back() == '.')) output.pop_back();
    if (output.empty()) output = fallback;
    if (output.size() > 80) output.resize(80);
    return output;
}

void write_json_atomic(const fs::path& path, const Json& value) {
    fs::create_directories(path.parent_path());
    const fs::path temporary = path.string() + ".tmp";
    {
        std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
        if (!out) throw std::runtime_error("Cannot write JSON file: " + temporary.string());
        out << boost::json::serialize(value) << '\n';
    }
    std::error_code ec;
    fs::rename(temporary, path, ec);
    if (ec) {
        fs::remove(path, ec);
        ec.clear();
        fs::rename(temporary, path, ec);
        if (ec) throw std::runtime_error("Cannot replace JSON file: " + path.string());
    }
}

Json read_json(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open JSON file: " + path.string());
    std::ostringstream buffer;
    buffer << in.rdbuf();
    boost::system::error_code ec;
    Json value = boost::json::parse(buffer.str(), ec);
    if (ec) throw std::runtime_error("Invalid JSON in " + path.string() + ": " + ec.message());
    return value;
}

}  // namespace thesis_sim
