// Worst-case CVaR over a Wasserstein ball. No Python types appear here.
//
// Names follow docs/maths.md, and "section N" in comments refers to that note:
//   x_ij   return of asset j in scenario i       w_j  portfolio weight
//   L_i    loss of scenario i, -(w . x_i)        s_j  scale of asset j
//   beta   tail probability (0.05 for 95% CVaR)  eps  radius of the ball
//   c_ij   room left before a bound              t_ij harmful move, 0 <= t_ij <= c_ij
//   q_i    probability taken from scenario i into the tail
//   mu     price of one unit of transport cost
#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace otstress {

// The inputs. The spans only point at the caller's arrays, they own nothing.
struct Problem {
    std::size_t n = 0;                // number of scenarios (rows)
    std::size_t d = 0;                // number of assets (columns)
    std::span<const double> returns;  // n * d values, one scenario after another
    std::span<const double> weights;  // d values
    std::span<const double> scale;    // d values, all > 0
    std::span<const double> lower;    // d values, may be -infinity
    std::span<const double> upper;    // d values, may be +infinity
    double beta = 0.05;
    int p = 2;  // 1 or 2
};

// Which scenarios form the worst beta of probability, and how much of each.
// There are `count` entries in `order`, worst first. All count fully (1/n)
// except the last, which has probability `last`.
struct Tail {
    std::vector<std::size_t> order;
    std::size_t count = 0;
    double last = 0.0;
};

// Number of scenarios that fit fully in the tail, floor(n * beta), plus what
// is left over as a fraction of one scenario.
struct TailSize {
    std::size_t full = 0;
    double fraction = 0.0;
};
TailSize tail_size(std::size_t n, double beta);

// Pick the scenarios with the largest scores. Ties go to the lower index.
void find_tail(std::span<const double> scores, double beta, Tail& tail);

// Plain CVaR of equally likely losses.
double cvar(std::span<const double> losses, double beta);

enum class SolveStatus {
    nominal,    // nothing to move: the radius or all weights are zero
    interior,   // the radius limits the loss
    saturated,  // the tail already sits in the worst corner
};

struct WorstCase {
    SolveStatus status = SolveStatus::nominal;
    double value = 0.0;       // reached by the distribution below
    double upper_bound = 0.0; // no distribution in the ball can exceed this
    double cost = 0.0;        // transport cost used, at most eps^p
    std::vector<double> q;    // n tail masses, adding up to beta
    std::vector<double> t;    // n * d harmful moves of that tail mass
};

enum class BreachStatus { reached, already_breached, unreachable };

struct Breach {
    BreachStatus status = BreachStatus::reached;
    double radius = 0.0;  // infinity when unreachable
};

// Set up once for a portfolio, then solve for as many radii as needed.
class Solver {
public:
    explicit Solver(const Problem& problem);

    double plain_cvar() const { return plain_cvar_; }
    double dual_norm() const { return dual_norm_; }
    double corner_loss() const { return corner_loss_; }  // infinity if unbounded

    double uncapped_value(double eps) const;
    double uncapped_breach(double limit) const;

    WorstCase solve(double eps);
    std::vector<double> sweep(std::span<const double> radii);
    Breach breach(double limit);

private:
    // Totals for the best response to one value of mu.
    struct Response {
        double cost = 0.0;   // sum of q_i * cost_i
        double value = 0.0;  // tail average of the moved losses
        double dual = 0.0;   // tail average of the scores
    };

    double best_move(std::size_t i, std::size_t j, double mu) const;
    Response respond(double mu);
    void add_solution(double mu, double share, WorstCase& result);
    void take_tail_mass(WorstCase& result) const;
    void finish(WorstCase& result, double upper_bound) const;

    Problem problem_;
    std::vector<double> abs_weight_;
    std::vector<double> loss_;
    std::vector<double> room_;  // c_ij
    std::vector<double> corner_cost_;
    std::vector<bool> unbounded_;
    bool any_unbounded_ = false;
    double plain_cvar_ = 0.0;
    double dual_norm_ = 0.0;
    double corner_loss_ = std::numeric_limits<double>::infinity();

    // Scratch space reused by every call to respond().
    std::vector<double> scenario_cost_, moved_loss_, score_;
    Tail tail_;
};

}  // namespace otstress
