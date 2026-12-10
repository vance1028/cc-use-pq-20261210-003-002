#pragma once
#include "comfort/audit.hpp"
#include <iosfwd>
#include <memory>
#include <vector>

namespace comfort {
// 分区板温度场与均匀板共用 Field 布局：仅保存内部节点，界面列节点两侧共享。
struct PartitionBalance {
    double input = 0.;          // 热源累计注入（全场，K·m²）
    double input_left = 0.;     // 左半区热源累计注入
    double input_right = 0.;    // 右半区热源累计注入
    double outward = 0.;       // 外边界累计出界热流（全场）
    double outward_left = 0.;  // 左半区外边界累计出界热流
    double outward_right = 0.; // 右半区外边界累计出界热流
    double integrated = 0.;   // 场内温度积分的离散增量
    double through_left = 0.; // 自左向右穿过界面的累计热流（左侧面，RK4 加权）
    double through_right = 0.;// 自左向右穿过界面的累计热流（右侧面，RK4 加权）
};

struct PartitionSnapshot {
    Tick time;
    Field field;
    PartitionBalance balance;
    std::size_t steps;
};

using PartitionHandler = std::function<void(const PartitionSnapshot&)>;

class PartitionOperator {
public:
    explicit PartitionOperator(const Problem& problem);
    // 空间算子：f_t = L f。相等材料时逐位等价于均匀板 Laplacian。
    void apply(const Field& field, Field& output) const;
    double rate_bound() const noexcept;
    Tick stable_step() const;
    // 归一化外边界出界热流（全场）。
    double outward_flux(const Field& field) const;
    // 单侧外边界出界热流：由离散散度恒等式定义，与区域能量求和严格配对。
    double side_conserved_outward(const Field& field, SourceSide side) const;
    // 界面法向通量：分别从左、右两侧以单边导数估计（扩散率已计入）。
    double interface_flux_left(const Field& field) const;
    double interface_flux_right(const Field& field) const;
    // 与界面列模板逐点一致的控制体面通量，沿 y 梯形积分，满足离散散度恒等式。
    double interface_conserved_flux(const Field& field) const;
    // 右侧面通量 aR(u_{jc+1}-u_jc)/dx，与右区控制体配对。
    double interface_conserved_flux_right(const Field& field) const;
    double interface_temperature_jump(const Field& field) const;
    int joint_column() const noexcept;
    double alpha(SourceSide side) const noexcept;
    const Grid& grid() const noexcept;
private:
    Problem problem_;
    Grid grid_;
    int joint_;
    double alpha_left_;
    double alpha_right_;
    std::vector<double> alpha_;   // 每列材料扩散率（界面列取平均）
    std::vector<double> cx_;       // 每列 x 方向主系数 a/dx^2
    double cy_;
    double rate_bound_;
    double dxx(const Field& field, int i, int j) const;
    double reflected_x(const Field& field, int i, int j) const;
    double reflected_y(const Field& field, int i, int j) const;
};

class PartitionSolver {
public:
    explicit PartitionSolver(const Problem& problem);
    void solve(const PartitionHandler& output) const;
    const PartitionOperator& op() const noexcept;
private:
    Problem problem_;
    PartitionOperator op_;
};

// 复合板独立解析参考：竖向界面透射特征函数 + y 向正弦模。
class PartitionReference {
public:
    explicit PartitionReference(const Problem& problem);
    ~PartitionReference();
    PartitionReference(const PartitionReference&);
    PartitionReference& operator=(const PartitionReference&);
    double evaluate(Tick time, double x, double y) const;
    // 单侧温度场积分（超温 K·m²）。
    double side_integral(Tick time, SourceSide side) const;
    // 解析界面法向热流（左右两侧由连续条件给出同一值）。
    double interface_flux(Tick time) const;
    // 截断级数变化量，用于确认特征函数截断充分。
    double truncation_delta(Tick time) const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
    Problem problem_;
};

struct InterfaceReading {
    double y;
    double temperature;
    double flux_left;
    double flux_right;
    double mismatch;
};

struct PartitionAssessment {
    Tick time;
    std::size_t steps;
    double max_error;
    double rms_error;
    double max_error_left;
    double max_error_right;
    double max_sensor_error;
    double max_boundary_error;
    double interface_jump;
    double interface_flux_mismatch;
    double interface_flux_error;   // 守恒面通量对解析参考
    double high_order_flux_error;  // 高阶单边导数对解析参考（独立核验）
    double interface_flux;
    double reference_interface_flux;
    double integral;
    double reference_integral;
    double integral_left;
    double integral_right;
    double reference_integral_left;
    double reference_integral_right;
    double reference_integral_left_at_zero;
    double reference_integral_right_at_zero;
    double input;
    double outward;
    double physical_residual;
    double left_residual;          // 左半区能量收支残差
    double right_residual;
    std::vector<comfort::SensorReading> sensors;
    std::vector<InterfaceReading> interface_samples;
    bool accuracy_pass;
};

struct PartitionRunResult {
    Problem plan;
    std::vector<PartitionAssessment> samples;
    PartitionSnapshot final;
    std::size_t steps;
    double maximum_error;
    double maximum_interface_flux_error;
    bool passed;
};

PartitionRunResult run_partition(const Problem& problem);
void write_partition_report(std::ostream& stream, const PartitionRunResult& result);

struct PartitionStudyRow {
    int cells;
    std::size_t steps;
    double rms_error;
    double max_error_left;
    double max_error_right;
    double interface_flux_error;
    double interface_jump;
    double observed_order;
    bool accuracy_pass;
};
struct PartitionStudy {
    std::vector<PartitionStudyRow> rows;
    bool convergence_pass;
    bool accuracy_pass;
};
PartitionStudy run_partition_study(const Problem& problem, const std::vector<int>& grid_sizes);
void write_partition_study(std::ostream& stream, const PartitionStudy& study);
} // namespace comfort
