#pragma once
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

namespace comfort {
using Tick = std::int64_t;
constexpr double seconds_per_tick = 1e-6;
constexpr int max_cells = 256;
constexpr std::size_t max_modes = 256;
constexpr std::size_t max_windows = 1024;
constexpr std::size_t max_outputs = 1024;

struct Mode {
    int x;
    int y;
    double amplitude;
};
enum class SourceSide { Both, Left, Right };
struct Window {
    Tick begin;
    Tick end;
    Mode source;
    SourceSide side = SourceSide::Both;
};
struct Sensor {
    std::string name;
    double x;
    double y;
};
// 竖向双材料接续面：x 为界面横坐标，两侧各自固定扩散率，热容量归一一致。
struct Joint {
    double x = 0.;
    double alpha_left = 0.1;
    double alpha_right = 0.1;
};
struct Problem {
    double width = 1.0;
    double height = 1.0;
    double diffusivity = 0.1;
    double ambient = 20.0;
    int nx = 16;
    int ny = 16;
    Tick duration = 10000;
    Tick max_step = 100;
    double accuracy = 0.02;
    std::vector<Mode> initial;
    std::vector<Window> sources;
    std::vector<Tick> outputs;
    std::vector<Sensor> sensors;
    std::optional<Joint> joint;
    bool partitioned() const noexcept { return joint.has_value(); }
    void validate() const;
    std::vector<Tick> events() const;
};

Problem read_problem(std::istream& stream);
Problem load_problem(const std::string& path);
void write_problem(std::ostream& stream, const Problem& problem);
std::string canonical_problem(const Problem& problem);
std::vector<Mode> active_sources(const Problem& problem, Tick at);
double seconds(Tick ticks);
std::uint64_t fingerprint(const std::string& bytes);
std::string hex_fingerprint(std::uint64_t number);
double mode_value(const Mode& mode, double x, double y, const Problem& problem);
double mode_decay(const Mode& mode, const Problem& problem);
} // namespace comfort
