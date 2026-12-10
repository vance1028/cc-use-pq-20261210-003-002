#include "test.hpp"
#include "comfort/partition.hpp"
#include <cmath>
#include <limits>
#include <sstream>

using namespace comfort;
using namespace testing;

namespace {
constexpr double pi = 3.14159265358979323846;

Problem bimaterial_example() {
    Problem p;
    p.width = p.height = 1.;
    p.nx = p.ny = 32;
    p.ambient = 20.;
    p.diffusivity = 0.1;
    p.joint = Joint{0.5, 0.1, 0.025};
    p.duration = 20000;
    p.max_step = 100;
    p.accuracy = 0.05;
    p.initial = {{1, 1, 1.5}};
    p.sources = {{2000, 9000, {1, 1, 6.}, SourceSide::Left},
                 {11000, 17000, {2, 1, 4.}, SourceSide::Right}};
    p.outputs = {0, 5000, 10000, 15000, 20000};
    p.sensors = {{"left_probe", 0.25, 0.5}, {"joint_probe", 0.5, 0.5},
                 {"right_probe", 0.75, 0.5}};
    return p;
}
} // namespace

TEST(partition_input_validation) {
    auto p = bimaterial_example();
    p.validate();
    // 接续面必须严格在几何内部。
    p.joint->x = 0.;
    rejects([&] { p.validate(); });
    p.joint->x = p.width;
    rejects([&] { p.validate(); });
    // 接续面必须与网格列重合。
    p = bimaterial_example();
    p.joint->x = 0.37;
    rejects([&] { p.validate(); });
    // 每侧至少两个单元。
    p = bimaterial_example();
    p.nx = p.ny = 8;
    p.joint->x = 0.125;
    rejects([&] { p.validate(); });
    // 基准扩散率须与某一侧一致，否则界面信息冲突。
    p = bimaterial_example();
    p.diffusivity = 0.07;
    rejects([&] { p.validate(); });
    // 单侧热源仅在分区计划中可用。
    p = bimaterial_example();
    p.joint.reset();
    rejects([&] { p.validate(); });
    // 缺少接续面时分区求解被拒绝。
    p = bimaterial_example();
    p.joint.reset();
    rejects([&] { run_partition(p); });
}

TEST(partition_canonical_roundtrip) {
    const auto p = bimaterial_example();
    const auto text = canonical_problem(p);
    REQUIRE(text.find("joint 0.5") != std::string::npos);
    REQUIRE(text.find("source_left") != std::string::npos);
    REQUIRE(text.find("source_right") != std::string::npos);
    std::istringstream stream(text);
    const auto recovered = read_problem(stream);
    REQUIRE(canonical_problem(recovered) == text);
    REQUIRE(recovered.joint.has_value());
    near(recovered.joint->alpha_left, 0.1, 0.);
    near(recovered.joint->alpha_right, 0.025, 0.);
    REQUIRE(recovered.sources[0].side == SourceSide::Left);
    REQUIRE(recovered.sources[1].side == SourceSide::Right);
}

TEST(equal_material_partition_matches_uniform) {
    auto p = bimaterial_example();
    p.joint->alpha_left = p.joint->alpha_right = p.diffusivity;
    p.sources.clear();
    const auto uniform = run_problem(p);
    const auto partition = run_partition(p);
    REQUIRE(uniform.final.field.size() == partition.final.field.size());
    double maximum = 0.;
    for (std::size_t i = 0; i < uniform.final.field.size(); ++i)
        maximum = std::max(maximum, std::abs(uniform.final.field[i] - partition.final.field[i]));
    near(maximum, 0., 0.);
}

TEST(partition_temperature_continuity_and_no_heat_creation) {
    const auto p = bimaterial_example();
    const auto run = run_partition(p);
    REQUIRE(run.samples.size() == p.outputs.size());
    for (const auto& row : run.samples) {
        // 共享界面列，温度跳变恒为零。
        near(row.interface_jump, 0., 0.);
        // 离散能量记账：全场与左右半区残差都达机器精度，界面不凭空生热。
        REQUIRE(std::abs(row.physical_residual) < 1e-10);
        REQUIRE(std::abs(row.left_residual) < 1e-9);
        REQUIRE(std::abs(row.right_residual) < 1e-9);
        // 外边界保持环境温度。
        near(row.max_boundary_error, 0., 0.);
    }
}

TEST(partition_one_sided_source_heats_only_that_side) {
    auto p = bimaterial_example();
    p.initial.clear();
    p.sources = {{2000, 9000, {1, 1, 6.}, SourceSide::Left}};
    const auto run = run_partition(p);
    const auto& mid = run.samples[2]; // t=10000，左源仍在作用
    // 左半区积分应增长，右半区在该时刻仅通过界面传热获得少量热量。
    REQUIRE(mid.integral_left > mid.integral_right);
    REQUIRE(mid.input > 0.);
    // 左测点升温高于右测点。
    const auto& left = mid.sensors[0];
    const auto& right = mid.sensors[2];
    REQUIRE(left.computed > right.computed);
}

TEST(partition_analytic_reference_matches_initial_field) {
    auto p = bimaterial_example();
    p.sources.clear();
    PartitionReference reference(p);
    double maximum = 0.;
    const Grid grid(p);
    for (int j = 1; j < grid.ny(); ++j)
        for (int i = 1; i < grid.nx(); ++i) {
            const double exact = 1.5 * std::sin(pi * grid.x(i)) *
                                 std::sin(pi * grid.y(j) / p.height);
            maximum = std::max(maximum, std::abs(reference.evaluate(0, grid.x(i), grid.y(j)) - exact));
        }
    REQUIRE(maximum < 1e-3);
}

TEST(partition_grid_convergence) {
    const auto study = run_partition_study(bimaterial_example(), {16, 32, 64});
    REQUIRE(study.convergence_pass);
    REQUIRE(study.accuracy_pass);
    // 界面通量连续性不匹配随网格细化单调下降。
    REQUIRE(study.rows[2].interface_flux_error < study.rows[0].interface_flux_error);
    REQUIRE(study.rows[1].observed_order >= 1.0);
}

TEST(partition_rejects_incomplete_domain) {
    // 输入不覆盖完整区域或界面信息冲突时明确拒绝。
    auto p = bimaterial_example();
    p.joint->alpha_left = -0.1;
    rejects([&] { p.validate(); });
    p = bimaterial_example();
    p.joint->alpha_right = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { p.validate(); });
    p = bimaterial_example();
    p.nx = p.ny = 64;
    p.joint->x = 0.5; // 与 64 网格对齐，应通过
    p.validate();
}
