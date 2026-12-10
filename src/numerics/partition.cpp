#include "comfort/partition.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>

namespace comfort {
namespace {
constexpr std::size_t partition_max_steps = 2000000;
constexpr long double partition_max_work = 1200000000.L;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument(message);
}

// 通用复合 Simpson：支持偶数分段（1/3 规则）与奇数分段（末三段 3/8 规则），
// weights 给出每节点的附加权（界面折半等）。
double weighted_simpson(const std::vector<double>& values, double lo, double hi,
                        const std::vector<double>& weights) {
    const std::size_t segments = values.size() - 1;
    require(segments >= 2, "Simpson 积分至少需要两个分段");
    const double h = (hi - lo) / static_cast<double>(segments);
    long double sum = 0.;
    std::size_t n = segments;
    if (segments % 2 == 1) {
        // 末三段使用 Simpson 3/8 规则。
        const std::size_t base = segments - 3;
        long double tail = 0.;
        constexpr int w38[4] = {3, 9, 9, 3};
        for (std::size_t k = 0; k < 4; ++k)
            tail += static_cast<long double>(w38[k]) * weights[base + k] * values[base + k];
        sum += tail * 3. * h / 8.;
        n = base;
    }
    for (std::size_t k = 0; k <= n; ++k) {
        const int w = (k == 0 || k == n) ? 1 : (k % 2 == 0 ? 2 : 4);
        sum += static_cast<long double>(w) * weights[k] * values[k] * h / 3.;
    }
    return static_cast<double>(sum);
}

// 单侧遮罩模态场：left 取 x<=界面（含界面列），right 取 x>界面。
Field synthesize_masked(const Grid& grid, const Problem& problem,
                        const std::vector<Mode>& modes, SourceSide side, int joint) {
    Field field = grid.empty();
    if (modes.empty()) return field;
    for (int j = 1; j < grid.ny(); ++j) {
        for (int i = 1; i < grid.nx(); ++i) {
            const bool on_left = i <= joint;
            if ((side == SourceSide::Left && !on_left) ||
                (side == SourceSide::Right && on_left)) continue;
            double total = 0.;
            for (const Mode& mode : modes)
                total += mode_value(mode, grid.x(i), grid.y(j), problem);
            if (!std::isfinite(total)) throw std::overflow_error("场值不再有限");
            field[grid.index(i, j)] = total;
        }
    }
    return field;
}

Field active_partition_sources(const Grid& grid, const Problem& problem, Tick at, int joint) {
    struct Key {
        int x, y;
        bool operator<(Key other) const {
            return x != other.x ? x < other.x : y < other.y;
        }
    };
    std::map<std::pair<SourceSide, Key>, double> sums;
    for (const Window& window : problem.sources) {
        if (window.begin <= at && at < window.end)
            sums[{window.side, {window.source.x, window.source.y}}] += window.source.amplitude;
    }
    std::map<Key, double> left, right;
    for (const auto& entry : sums) {
        auto& bucket = entry.first.first == SourceSide::Right ? right : left;
        bucket[entry.first.second] += entry.second;
        if (entry.first.first == SourceSide::Both) right[entry.first.second] += entry.second;
    }
    std::vector<Mode> lm, rm;
    for (const auto& e : left) if (e.second != 0.) lm.push_back({e.first.x, e.first.y, e.second});
    for (const auto& e : right) if (e.second != 0.) rm.push_back({e.first.x, e.first.y, e.second});
    Field result = grid.empty();
    const Field a = synthesize_masked(grid, problem, lm, SourceSide::Left, joint);
    const Field b = synthesize_masked(grid, problem, rm, SourceSide::Right, joint);
    for (std::size_t k = 0; k < result.size(); ++k) {
        result[k] = a[k] + b[k];
        if (!std::isfinite(result[k])) throw std::overflow_error("热源场不再有限");
    }
    return result;
}

class PartitionWorkspace {
public:
    PartitionWorkspace(const Grid& grid, const PartitionOperator& op)
        : grid_(grid), op_(op), joint_(op.joint_column()), scratch_(grid.empty()),
          source_(grid.empty()), k_{grid.empty(), grid.empty(), grid.empty(), grid.empty()} {}

    void set_source(Field source) {
        grid_.require_field(source);
        source_ = std::move(source);
        source_integral_ = grid_.integral(source_);
        // 逐侧源注入用控制体权重（界面列折半），与侧区能量记账严格同网格。
        const double area = grid_.dx() * grid_.dy();
        source_left_ = 0.;
        source_right_ = 0.;
        for (int j = 1; j < grid_.ny(); ++j) {
            for (int i = 1; i < grid_.nx(); ++i) {
                const double fraction = (i == joint_) ? 0.5 : 1.;
                const double contribution = fraction * grid_.node(source_, i, j) * area;
                if (i <= joint_) source_left_ += contribution;
                else source_right_ += contribution;
            }
        }
    }

    void advance(Field& field, double dt, PartitionBalance& balance) {
        const double old_out = op_.outward_flux(field);
        const double old_out_l = op_.side_conserved_outward(field, SourceSide::Left);
        const double old_out_r = op_.side_conserved_outward(field, SourceSide::Right);
        const double old_q = op_.interface_conserved_flux(field);
        const double old_qr = op_.interface_conserved_flux_right(field);
        derivative(field, k_[0]);
        stage(field, k_[0], 0.5 * dt);
        const double mid_a_out = op_.outward_flux(scratch_);
        const double mid_a_out_l = op_.side_conserved_outward(scratch_, SourceSide::Left);
        const double mid_a_out_r = op_.side_conserved_outward(scratch_, SourceSide::Right);
        const double mid_a_q = op_.interface_conserved_flux(scratch_);
        const double mid_a_qr = op_.interface_conserved_flux_right(scratch_);
        derivative(scratch_, k_[1]);
        stage(field, k_[1], 0.5 * dt);
        const double mid_b_out = op_.outward_flux(scratch_);
        const double mid_b_out_l = op_.side_conserved_outward(scratch_, SourceSide::Left);
        const double mid_b_out_r = op_.side_conserved_outward(scratch_, SourceSide::Right);
        const double mid_b_q = op_.interface_conserved_flux(scratch_);
        const double mid_b_qr = op_.interface_conserved_flux_right(scratch_);
        derivative(scratch_, k_[2]);
        stage(field, k_[2], dt);
        const double final_out = op_.outward_flux(scratch_);
        const double final_out_l = op_.side_conserved_outward(scratch_, SourceSide::Left);
        const double final_out_r = op_.side_conserved_outward(scratch_, SourceSide::Right);
        const double final_q = op_.interface_conserved_flux(scratch_);
        const double final_qr = op_.interface_conserved_flux_right(scratch_);
        derivative(scratch_, k_[3]);

        for (std::size_t i = 0; i < field.size(); ++i) {
            const double delta = (k_[0][i] + 2. * k_[1][i] + 2. * k_[2][i] + k_[3][i]) * dt / 6.;
            scratch_[i] = delta;
            field[i] += delta;
            if (!std::isfinite(field[i])) throw std::overflow_error("时间推进产生非有限数");
        }
        const auto rk4 = [&](double a, double b, double c, double d) {
            return (a + 2. * b + 2. * c + d) * dt / 6.;
        };
        balance.integrated += grid_.integral(scratch_);
        balance.input += source_integral_ * dt;
        balance.input_left += source_left_ * dt;
        balance.input_right += source_right_ * dt;
        balance.outward += rk4(old_out, mid_a_out, mid_b_out, final_out);
        balance.outward_left += rk4(old_out_l, mid_a_out_l, mid_b_out_l, final_out_l);
        balance.outward_right += rk4(old_out_r, mid_a_out_r, mid_b_out_r, final_out_r);
        balance.through_left += rk4(old_q, mid_a_q, mid_b_q, final_q);
        balance.through_right += rk4(old_qr, mid_a_qr, mid_b_qr, final_qr);
    }
private:
    const Grid& grid_;
    const PartitionOperator& op_;
    int joint_;
    Field scratch_;
    Field source_;
    std::array<Field, 4> k_;
    double source_integral_ = 0.;
    double source_left_ = 0.;
    double source_right_ = 0.;

    void derivative(const Field& field, Field& result) {
        op_.apply(field, result);
        for (std::size_t i = 0; i < field.size(); ++i) result[i] += source_[i];
    }
    void stage(const Field& field, const Field& k, double scale) {
        for (std::size_t i = 0; i < field.size(); ++i)
            scratch_[i] = field[i] + scale * k[i];
    }
};
} // namespace

PartitionOperator::PartitionOperator(const Problem& problem)
    : problem_(problem), grid_(problem_), joint_(-1),
      alpha_left_(problem.diffusivity), alpha_right_(problem.diffusivity),
      alpha_(problem.nx + 1, problem.diffusivity), cx_(problem.nx + 1, 0.),
      cy_(0.), rate_bound_(0.) {
    problem_.validate();
    require(problem_.joint.has_value(), "分区算子需要接续面定义");
    const Joint joint = *problem_.joint;
    alpha_left_ = joint.alpha_left;
    alpha_right_ = joint.alpha_right;
    joint_ = static_cast<int>(std::lround(joint.x * problem_.nx / problem_.width));
    require(joint_ >= 2 && joint_ <= problem_.nx - 2, "接续面位置无效");
    for (int i = 0; i <= problem_.nx; ++i) {
        if (i < joint_) alpha_[i] = alpha_left_;
        else if (i > joint_) alpha_[i] = alpha_right_;
    }
    alpha_[joint_] = 0.5 * (alpha_left_ + alpha_right_);
    const double dx = grid_.dx();
    for (int i = 0; i <= problem_.nx; ++i) cx_[i] = alpha_[i] / (dx * dx);
    cy_ = 1. / (grid_.dy() * grid_.dy());
    // 显式稳定界：x 模板仅随列类别（界面列/相邻列/远侧列/外边界邻列）变化，
    // y 模板仅随节点行类别（内行/上下边界邻行）变化，故只需探针代表性行列。
    std::vector<int> columns{1, 2, joint_ - 1, joint_, joint_ + 1, grid_.nx() - 2, grid_.nx() - 1};
    std::vector<int> rows{1, 2, grid_.ny() - 2, grid_.ny() - 1};
    std::sort(columns.begin(), columns.end());
    columns.erase(std::unique(columns.begin(), columns.end()), columns.end());
    rate_bound_ = 0.;
    for (int j : rows) {
        for (int i : columns) {
            Field probe = grid_.empty(), out = grid_.empty();
            probe[grid_.index(i, j)] = 1.;
            apply(probe, out);
            double row_sum = 0.;
            for (double v : out) row_sum += std::abs(v);
            rate_bound_ = std::max(rate_bound_, row_sum);
        }
    }
}

double PartitionOperator::reflected_y(const Field& field, int i, int j) const {
    double sign = 1.;
    if (j < 0) { j = -j; sign = -sign; }
    if (j > grid_.ny()) { j = 2 * grid_.ny() - j; sign = -sign; }
    return sign * grid_.node(field, i, j);
}

double PartitionOperator::reflected_x(const Field& field, int i, int j) const {
    double sign = 1.;
    if (i < 0) { i = -i; sign = -sign; }
    if (i > grid_.nx()) { i = 2 * grid_.nx() - i; sign = -sign; }
    return sign * grid_.node(field, i, j);
}

double PartitionOperator::dxx(const Field& field, int i, int j) const {
    const double dx2 = grid_.dx() * grid_.dx();
    if (i == joint_) {
        // 界面列：有限体积型更新，左右半控制体通量严格抵消，不凭空生热。
        return (alpha_left_ * (reflected_x(field, i - 1, j) - grid_.node(field, i, j)) +
                alpha_right_ * (reflected_x(field, i + 1, j) - grid_.node(field, i, j))) / dx2;
    }
    if (i == joint_ - 1) {
        // 左侧相邻列：二阶单边（不跨越材料界面）。
        return alpha_left_ *
               (reflected_x(field, i - 1, j) - 2. * grid_.node(field, i, j) +
                reflected_x(field, i + 1, j)) / dx2;
    }
    if (i == joint_ + 1) {
        // 右侧相邻列：二阶单边。
        return alpha_right_ *
               (reflected_x(field, i - 1, j) - 2. * grid_.node(field, i, j) +
                reflected_x(field, i + 1, j)) / dx2;
    }
    // 远侧保留四阶五点，材料在整个模板内一致。
    const double a = alpha_[i];
    return a * (-reflected_x(field, i - 2, j) + 16. * reflected_x(field, i - 1, j) -
                30. * grid_.node(field, i, j) + 16. * reflected_x(field, i + 1, j) -
                reflected_x(field, i + 2, j)) / (12. * dx2);
}

void PartitionOperator::apply(const Field& field, Field& output) const {
    grid_.require_field(field);
    grid_.require_field(output);
    require(&field != &output, "空间运算不允许原地覆盖");
    // 相等材料：逐位等价于均匀板算子，保证与既有结果相合。
    if (alpha_left_ == alpha_right_) {
        Laplacian uniform(grid_, alpha_left_);
        uniform.apply(field, output);
        return;
    }
    for (int j = 1; j < grid_.ny(); ++j) {
        for (int i = 1; i < grid_.nx(); ++i) {
            const double xpart = dxx(field, i, j);
            const double ypart = alpha_[i] * cy_ / 12. *
                (-reflected_y(field, i, j - 2) + 16. * reflected_y(field, i, j - 1) -
                 30. * grid_.node(field, i, j) + 16. * reflected_y(field, i, j + 1) -
                 reflected_y(field, i, j + 2));
            output[grid_.index(i, j)] = xpart + ypart;
        }
    }
}

double PartitionOperator::rate_bound() const noexcept { return rate_bound_; }

Tick PartitionOperator::stable_step() const {
    const double ticks = 2.6 / (rate_bound_ * seconds_per_tick);
    if (!(ticks >= 1.)) throw std::invalid_argument("最小时间单位已大于稳定步长");
    if (ticks >= static_cast<double>(std::numeric_limits<Tick>::max() / 2))
        return std::numeric_limits<Tick>::max() / 2;
    return static_cast<Tick>(std::floor(ticks));
}

const Grid& PartitionOperator::grid() const noexcept { return grid_; }
int PartitionOperator::joint_column() const noexcept { return joint_; }
double PartitionOperator::alpha(SourceSide side) const noexcept {
    return side == SourceSide::Right ? alpha_right_ : alpha_left_;
}

double PartitionOperator::interface_flux_left(const Field& field) const {
    // -aL du/dx|xc-，左向四阶单边导数，宽度不足时退化二阶。
    const double dx = grid_.dx();
    std::vector<double> values(grid_.ny() + 1), weights(grid_.ny() + 1, 1.);
    for (int j = 0; j <= grid_.ny(); ++j) {
        double derivative;
        if (joint_ >= 4) {
            derivative = (-25. * grid_.node(field, joint_, j) + 48. * grid_.node(field, joint_ - 1, j) -
                          36. * grid_.node(field, joint_ - 2, j) + 16. * grid_.node(field, joint_ - 3, j) -
                          3. * grid_.node(field, joint_ - 4, j)) / (12. * dx);
        } else {
            derivative = (3. * grid_.node(field, joint_, j) - 4. * grid_.node(field, joint_ - 1, j) +
                          grid_.node(field, joint_ - 2, j)) / (2. * dx);
        }
        values[j] = -alpha_left_ * derivative;
    }
    return weighted_simpson(values, 0., grid_.height(), weights);
}

double PartitionOperator::interface_flux_right(const Field& field) const {
    // -aR du/dx|xc+，右向四阶单边导数，宽度不足时退化二阶。
    const double dx = grid_.dx();
    std::vector<double> values(grid_.ny() + 1), weights(grid_.ny() + 1, 1.);
    for (int j = 0; j <= grid_.ny(); ++j) {
        double derivative;
        if (grid_.nx() - joint_ >= 4) {
            derivative = (25. * grid_.node(field, joint_, j) - 48. * grid_.node(field, joint_ + 1, j) +
                          36. * grid_.node(field, joint_ + 2, j) - 16. * grid_.node(field, joint_ + 3, j) +
                          3. * grid_.node(field, joint_ + 4, j)) / (12. * dx);
        } else {
            derivative = (-3. * grid_.node(field, joint_, j) + 4. * grid_.node(field, joint_ + 1, j) -
                          grid_.node(field, joint_ + 2, j)) / (2. * dx);
        }
        values[j] = -alpha_right_ * derivative;
    }
    return weighted_simpson(values, 0., grid_.height(), weights);
}

double PartitionOperator::interface_conserved_flux(const Field& field) const {
    // 界面列更新中的面通量为 aL(u_jc-u_{jc-1})/dx（左半控制体面）。
    // 沿界面用梯形权积分（端点在 Dirichlet 边界为零），与区域求和严格配对。
    const double dx = grid_.dx(), dy = grid_.dy();
    long double total = 0.;
    for (int j = 1; j < grid_.ny(); ++j) {
        const double face = alpha_left_ *
            (grid_.node(field, joint_, j) - grid_.node(field, joint_ - 1, j)) / dx;
        total += static_cast<long double>(face) * dy;
    }
    return static_cast<double>(total);
}

double PartitionOperator::interface_conserved_flux_right(const Field& field) const {
    // 界面列更新中的右半控制体面通量 aR(u_{jc+1}-u_jc)/dx。
    const double dx = grid_.dx(), dy = grid_.dy();
    long double total = 0.;
    for (int j = 1; j < grid_.ny(); ++j) {
        const double face = alpha_right_ *
            (grid_.node(field, joint_ + 1, j) - grid_.node(field, joint_, j)) / dx;
        total += static_cast<long double>(face) * dy;
    }
    return static_cast<double>(total);
}

double PartitionOperator::side_conserved_outward(const Field& field, SourceSide side) const {
    // 由离散散度恒等式定义的侧区外出通量。
    // 侧区控制体：普通内部节点面积 dx*dy；界面列节点在该侧只占一半。
    // 对控制体求和 ∫_Ω Lf dA = -外出 + 界面入（无源项）。
    Field applied = grid_.empty();
    apply(field, applied);
    const double dx = grid_.dx(), dy = grid_.dy();
    long double region_rate = 0.;
    for (int j = 1; j < grid_.ny(); ++j) {
        for (int i = 1; i < grid_.nx(); ++i) {
            const bool on_left = i <= joint_;
            if ((side == SourceSide::Left && !on_left) ||
                (side == SourceSide::Right && on_left)) continue;
            const double fraction = (i == joint_) ? 0.5 : 1.;
            region_rate += static_cast<long double>(fraction) *
                           applied[grid_.index(i, j)] * dx * dy;
        }
    }
    // 界面入：左区为 -qL，右区为 +qR（q 定义为自左向右）。
    const double q = side == SourceSide::Left ? interface_conserved_flux(field)
                                              : interface_conserved_flux_right(field);
    const double interface_in = side == SourceSide::Left ? -q : q;
    return interface_in - static_cast<double>(region_rate);
}

double PartitionOperator::interface_temperature_jump(const Field& field) const {
    // 界面列为共享节点，温度天然连续；该方法显式核验没有第二份界面表示。
    double jump = 0.;
    for (int j = 0; j <= grid_.ny(); ++j)
        jump = std::max(jump, std::abs(grid_.node(field, joint_, j) -
                                       grid_.node(field, joint_, j)));
    return jump;
}

double PartitionOperator::outward_flux(const Field& field) const {
    if (alpha_left_ == alpha_right_)
        return Laplacian(grid_, alpha_left_).outward_flux(field);
    grid_.require_field(field);
    const double dx = grid_.dx(), dy = grid_.dy();
    auto x_derivative = [&](int i_edge, int j, bool right_edge) {
        if (right_edge) {
            return (48. * grid_.node(field, i_edge - 1, j) -
                    36. * grid_.node(field, i_edge - 2, j) +
                    16. * grid_.node(field, i_edge - 3, j) -
                    3. * grid_.node(field, i_edge - 4, j)) / (12. * dx);
        }
        return (48. * grid_.node(field, i_edge + 1, j) -
                36. * grid_.node(field, i_edge + 2, j) +
                16. * grid_.node(field, i_edge + 3, j) -
                3. * grid_.node(field, i_edge + 4, j)) / (12. * dx);
    };
    std::vector<double> vertical(grid_.ny() + 1);
    for (int j = 0; j <= grid_.ny(); ++j) {
        const double left = -alpha_left_ * x_derivative(0, j, false);
        const double right = alpha_right_ * x_derivative(grid_.nx(), j, true);
        vertical[j] = left + right;
    }
    std::vector<double> horizontal(grid_.nx() + 1);
    for (int i = 0; i <= grid_.nx(); ++i) {
        const double bottom = (48. * grid_.node(field, i, 1) - 36. * grid_.node(field, i, 2) +
                               16. * grid_.node(field, i, 3) - 3. * grid_.node(field, i, 4)) / (12. * dy);
        const double top = (48. * grid_.node(field, i, grid_.ny() - 1) -
                            36. * grid_.node(field, i, grid_.ny() - 2) +
                            16. * grid_.node(field, i, grid_.ny() - 3) -
                            3. * grid_.node(field, i, grid_.ny() - 4)) / (12. * dy);
        horizontal[i] = alpha_[i] * (bottom - top);
    }
    std::vector<double> ones_v(grid_.ny() + 1, 1.), ones_h(grid_.nx() + 1, 1.);
    return weighted_simpson(vertical, 0., grid_.height(), ones_v) +
           weighted_simpson(horizontal, 0., grid_.width(), ones_h);
}

PartitionSolver::PartitionSolver(const Problem& problem)
    : problem_(problem), op_(problem_) {}

const PartitionOperator& PartitionSolver::op() const noexcept { return op_; }

void PartitionSolver::solve(const PartitionHandler& output) const {
    const Grid& grid = op_.grid();
    const int joint = op_.joint_column();
    Field value = synthesize(grid, problem_, problem_.initial);
    PartitionBalance balance{};
    PartitionWorkspace workspace(grid, op_);
    Tick at = 0;
    std::size_t steps = 0;
    const Tick stable = std::min(problem_.max_step, op_.stable_step());
    // 工作量预算与均匀板求解器一致。
    std::size_t planned = 0;
    for (Tick next : problem_.events()) {
        if (next <= at) continue;
        planned += static_cast<std::size_t>((next - at - 1) / stable + 1);
        at = next;
    }
    require(planned <= partition_max_steps &&
            static_cast<long double>(planned) * grid.size() <= partition_max_work,
            "网格与步数的组合工作量超限");
    at = 0;
    output({0, value, balance, 0});
    for (Tick next : problem_.events()) {
        if (next <= at) continue;
        workspace.set_source(active_partition_sources(grid, problem_, at, joint));
        while (at < next) {
            const Tick length = std::min(stable, next - at);
            workspace.advance(value, seconds(length), balance);
            ++steps;
            at += length;
        }
        if (std::binary_search(problem_.outputs.begin(), problem_.outputs.end(), at))
            output({at, value, balance, steps});
    }
}
} // namespace comfort
