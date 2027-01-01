#include "solver.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace otstress {

namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::invalid_argument(message);
    }
}

void check(const Problem& problem) {
    const std::size_t n = problem.n;
    const std::size_t d = problem.d;
    require(n > 0 && d > 0, "at least one scenario and one asset are needed");
    require(problem.returns.size() == n * d, "returns must hold n * d values");
    require(problem.weights.size() == d && problem.scale.size() == d &&
                problem.lower.size() == d && problem.upper.size() == d,
            "weights, scale and bounds need one value per asset");
    require(problem.beta > 0 && problem.beta < 1, "beta must be between 0 and 1");
    require(problem.p == 1 || problem.p == 2, "p must be 1 or 2");
    for (std::size_t j = 0; j < d; ++j) {
        require(std::isfinite(problem.weights[j]), "weights must be finite");
        require(problem.scale[j] > 0 && std::isfinite(problem.scale[j]),
                "scales must be positive and finite");
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            const double x = problem.returns[i * d + j];
            require(std::isfinite(x), "returns must be finite");
            require(x >= problem.lower[j] && x <= problem.upper[j],
                    "a return lies outside its bounds");
        }
    }
}

// Add up score_i * (probability of i in the tail).
double tail_sum(const Tail& tail, std::span<const double> values) {
    const double each = 1.0 / static_cast<double>(values.size());
    double sum = 0.0;
    for (std::size_t k = 0; k + 1 < tail.count; ++k) {
        sum += values[tail.order[k]];
    }
    return sum * each + tail.last * values[tail.order[tail.count - 1]];
}

}  // namespace

TailSize tail_size(std::size_t n, double beta) {
    double size = static_cast<double>(n) * beta;
    // 1000 * 0.05 may come out a hair away from 50. Snap it to 50.
    const double nearest = std::round(size);
    if (std::abs(size - nearest) <= 1e-12 * size) {
        size = nearest;
    }
    const double full = std::floor(size);
    return {static_cast<std::size_t>(full), size - full};
}

void find_tail(std::span<const double> scores, double beta, Tail& tail) {
    const std::size_t n = scores.size();
    const TailSize size = tail_size(n, beta);
    const double each = 1.0 / static_cast<double>(n);

    tail.count = size.full + (size.fraction > 0 ? 1 : 0);
    tail.last = size.fraction > 0 ? size.fraction * each : each;
    tail.order.resize(n);
    std::iota(tail.order.begin(), tail.order.end(), std::size_t{0});

    // A full sort is not needed. nth_element puts the scenario on the boundary
    // in its sorted place, with every worse one before it.
    const auto worse = [&](std::size_t a, std::size_t b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    };
    const auto boundary = tail.order.begin() + static_cast<std::ptrdiff_t>(tail.count - 1);
    std::nth_element(tail.order.begin(), boundary, tail.order.end(), worse);
}

double cvar(std::span<const double> losses, double beta) {
    require(!losses.empty(), "at least one loss is needed");
    require(beta > 0 && beta < 1, "beta must be between 0 and 1");
    Tail tail;
    find_tail(losses, beta, tail);
    return tail_sum(tail, losses) / beta;
}

Solver::Solver(const Problem& problem) : problem_(problem) {
    check(problem);
    const std::size_t n = problem.n;
    const std::size_t d = problem.d;

    // Dual norm of the weights, section 1.
    abs_weight_.resize(d);
    double largest = 0.0;
    double sum_of_squares = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
        abs_weight_[j] = std::abs(problem.weights[j]);
        const double v = abs_weight_[j] * problem.scale[j];
        largest = std::max(largest, v);
        sum_of_squares += v * v;
    }
    dual_norm_ = problem.p == 1 ? largest : std::sqrt(sum_of_squares);

    // Losses, and the room left in the harmful direction, section 3.
    loss_.assign(n, 0.0);
    room_.assign(n * d, 0.0);
    unbounded_.assign(d, false);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            const double w = problem.weights[j];
            const double x = problem.returns[i * d + j];
            loss_[i] -= w * x;
            if (w > 0) {
                room_[i * d + j] = x - problem.lower[j];
            } else if (w < 0) {
                room_[i * d + j] = problem.upper[j] - x;
            }
            if (std::isinf(room_[i * d + j])) {
                unbounded_[j] = true;
                any_unbounded_ = true;
            }
        }
    }
    plain_cvar_ = cvar(loss_, problem.beta);

    // The worst corner has the same loss whichever scenario moves there.
    if (!any_unbounded_) {
        corner_loss_ = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double w = problem.weights[j];
            if (w != 0) {
                corner_loss_ -= w * (w > 0 ? problem.lower[j] : problem.upper[j]);
            }
        }
        corner_cost_.assign(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                const double scaled = room_[i * d + j] / problem.scale[j];
                corner_cost_[i] += problem.p == 1 ? scaled : scaled * scaled;
            }
        }
    }

    scenario_cost_.resize(n);
    moved_loss_.resize(n);
    score_.resize(n);
}

// Section 2: the formula without bounds.
double Solver::uncapped_value(double eps) const {
    return plain_cvar_ + eps * std::pow(problem_.beta, -1.0 / problem_.p) * dual_norm_;
}

double Solver::uncapped_breach(double limit) const {
    if (plain_cvar_ >= limit) {
        return 0.0;
    }
    return std::pow(problem_.beta, 1.0 / problem_.p) * (limit - plain_cvar_) / dual_norm_;
}

// Section 4: the move that maximises |w_j| t - mu * cost(t) on [0, c_ij].
double Solver::best_move(std::size_t i, std::size_t j, double mu) const {
    const double c = room_[i * problem_.d + j];
    const double a = abs_weight_[j];
    const double s = problem_.scale[j];
    if (problem_.p == 1) {
        return a * s > mu ? c : 0.0;
    }
    return std::min(a * s * s / (2.0 * mu), c);
}

Solver::Response Solver::respond(double mu) {
    const std::size_t d = problem_.d;
    for (std::size_t i = 0; i < problem_.n; ++i) {
        double cost = 0.0;
        double gain = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            const double t = best_move(i, j, mu);
            const double scaled = t / problem_.scale[j];
            cost += problem_.p == 1 ? scaled : scaled * scaled;
            gain += abs_weight_[j] * t;
        }
        scenario_cost_[i] = cost;
        moved_loss_[i] = loss_[i] + gain;
        score_[i] = moved_loss_[i] - mu * cost;
    }
    find_tail(score_, problem_.beta, tail_);
    return {tail_sum(tail_, scenario_cost_), tail_sum(tail_, moved_loss_) / problem_.beta,
            tail_sum(tail_, score_) / problem_.beta};
}

// Use the scenarios in tail_ as they are, without mixing.
void Solver::take_tail_mass(WorstCase& result) const {
    for (std::size_t k = 0; k < tail_.count; ++k) {
        result.q[tail_.order[k]] =
            k + 1 == tail_.count ? tail_.last : 1.0 / static_cast<double>(problem_.n);
    }
}

// Add `share` of the solution at mu to the result. While adding, result.t
// holds mass times move (z = q * t), because that is what may be mixed.
void Solver::add_solution(double mu, double share, WorstCase& result) {
    if (share <= 0) {
        return;
    }
    respond(mu);  // fills tail_
    const std::size_t d = problem_.d;
    const double each = 1.0 / static_cast<double>(problem_.n);
    for (std::size_t k = 0; k < tail_.count; ++k) {
        const std::size_t i = tail_.order[k];
        const double mass = share * (k + 1 == tail_.count ? tail_.last : each);
        result.q[i] += mass;
        for (std::size_t j = 0; j < d; ++j) {
            result.t[i * d + j] += mass * best_move(i, j, mu);
        }
    }
}

// Turn z back into moves, then measure the value and cost of the distribution
// that will really be handed out.
void Solver::finish(WorstCase& result, double upper_bound) const {
    const std::size_t d = problem_.d;
    double total = 0.0;
    result.cost = 0.0;
    for (std::size_t i = 0; i < problem_.n; ++i) {
        if (result.q[i] <= 0) {
            continue;
        }
        double loss = loss_[i];
        double cost = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
            double& t = result.t[i * d + j];
            t = std::min(t / result.q[i], room_[i * d + j]);
            loss += abs_weight_[j] * t;
            const double scaled = t / problem_.scale[j];
            cost += problem_.p == 1 ? scaled : scaled * scaled;
        }
        total += result.q[i] * loss;
        result.cost += result.q[i] * cost;
    }
    result.value = total / problem_.beta;
    result.upper_bound = upper_bound;

    // Step 7: the two bounds must agree, otherwise the answer is not trusted.
    if (!(std::abs(upper_bound - result.value) <=
          1e-9 * std::max(1.0, std::abs(result.value)))) {
        throw std::runtime_error("the solver's lower and upper bounds do not agree");
    }
}

// Section 4, steps 1 to 7.
WorstCase Solver::solve(double eps) {
    require(eps >= 0 && std::isfinite(eps), "the radius must be finite and not negative");
    const std::size_t n = problem_.n;
    const std::size_t d = problem_.d;
    const double beta = problem_.beta;
    const double budget = problem_.p == 1 ? eps : eps * eps;
    require(std::isfinite(budget), "the radius is too large");

    WorstCase result;
    result.q.assign(n, 0.0);
    result.t.assign(n * d, 0.0);

    // Step 1: nothing to move.
    if (budget == 0 || dual_norm_ == 0) {
        find_tail(loss_, beta, tail_);
        take_tail_mass(result);
        finish(result, plain_cvar_);
        return result;
    }

    // Step 2: can the cheapest beta of mass reach the worst corner?
    if (!any_unbounded_) {
        std::vector<double> negative_cost(n);
        for (std::size_t i = 0; i < n; ++i) {
            negative_cost[i] = -corner_cost_[i];
        }
        find_tail(negative_cost, beta, tail_);
        if (-tail_sum(tail_, negative_cost) <= budget) {
            take_tail_mass(result);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < d; ++j) {
                    result.t[i * d + j] = result.q[i] * room_[i * d + j];
                }
            }
            result.status = SolveStatus::saturated;
            finish(result, corner_loss_);
            return result;
        }
    }
    result.status = SolveStatus::interior;

    // Step 3: a bracket for mu. A higher price means less is moved, so the
    // cost is at most the budget at `high`.
    double low = 0.0;
    double high = 0.0;
    if (problem_.p == 1) {
        high = dual_norm_;
        for (std::size_t j = 0; j < d; ++j) {
            if (unbounded_[j]) {
                low = std::max(low, abs_weight_[j] * problem_.scale[j]);
            }
        }
    } else {
        high = std::sqrt(beta) * dual_norm_ / (2.0 * eps) * (1.0 + 1e-12);
    }

    // Step 4: for p = 1, money left at the lowest price buys extra moves of
    // the unbounded assets, which never run out of room.
    if (low > 0) {
        const Response at_low = respond(low);
        if (at_low.cost <= budget) {
            add_solution(low, 1.0, result);
            std::size_t tied = 0;
            for (std::size_t j = 0; j < d; ++j) {
                tied += unbounded_[j] && abs_weight_[j] * problem_.scale[j] == low ? 1 : 0;
            }
            // Spread evenly over the tail and over equally good assets.
            const double extra = (budget - at_low.cost) / beta / static_cast<double>(tied);
            for (std::size_t j = 0; j < d; ++j) {
                if (unbounded_[j] && abs_weight_[j] * problem_.scale[j] == low) {
                    for (std::size_t i = 0; i < n; ++i) {
                        result.t[i * d + j] += result.q[i] * extra * problem_.scale[j];
                    }
                }
            }
            finish(result, at_low.dual + low * budget / beta);
            return result;
        }
    }

    // Step 5: bisect until the bracket cannot shrink in floating point.
    for (int step = 0; step < 300; ++step) {
        const double middle = low + (high - low) / 2.0;
        if (middle == low || middle == high) {
            break;
        }
        if (respond(middle).cost > budget) {
            low = middle;
        } else {
            high = middle;
        }
    }

    // Step 6: mix the two ends so that the budget is met.
    const Response at_high = respond(high);
    double share_low = 0.0;
    double upper_bound = at_high.dual + high * budget / beta;
    if (low > 0) {
        const Response at_low = respond(low);
        upper_bound = std::min(upper_bound, at_low.dual + low * budget / beta);
        if (at_low.cost > at_high.cost) {
            share_low = (budget - at_high.cost) / (at_low.cost - at_high.cost);
            share_low = std::clamp(share_low, 0.0, 1.0);
        }
    }
    add_solution(high, 1.0 - share_low, result);
    add_solution(low, share_low, result);
    finish(result, upper_bound);
    return result;
}

std::vector<double> Solver::sweep(std::span<const double> radii) {
    std::vector<double> values;
    values.reserve(radii.size());
    for (const double eps : radii) {
        values.push_back(solve(eps).value);
    }
    return values;
}

// Section 5: the smallest radius that reaches the limit.
Breach Solver::breach(double limit) {
    require(std::isfinite(limit), "the limit must be finite");
    if (plain_cvar_ >= limit) {
        return {BreachStatus::already_breached, 0.0};
    }
    // The corner loss is a sum with rounding errors. Losing everything may come
    // out as 0.9999999999999999, which must still reach a limit of 1.
    const double close = 1e-13 * std::max(1.0, std::abs(limit));
    if (corner_loss_ < limit - close) {
        return {BreachStatus::unreachable, infinity};
    }

    // Bounds only make the loss smaller, so the uncapped radius is a lower
    // bound. It is the exact answer when no bound binds.
    double low = uncapped_breach(limit);
    // A saturated solve sits in the corner, which reaches the limit (see above).
    const auto reaches = [&](double eps) {
        const WorstCase worst = solve(eps);
        return worst.status == SolveStatus::saturated || worst.value >= limit - close;
    };
    if (reaches(low)) {
        return {BreachStatus::reached, low};
    }
    double high = 2.0 * low;
    while (!reaches(high)) {
        low = high;
        high *= 2.0;
    }
    for (int step = 0; step < 200; ++step) {
        const double middle = low + (high - low) / 2.0;
        if (middle == low || middle == high) {
            break;
        }
        if (reaches(middle)) {
            high = middle;
        } else {
            low = middle;
        }
    }
    return {BreachStatus::reached, high};
}

}  // namespace otstress
