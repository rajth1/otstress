#include "bootstrap.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>

#include "solver.hpp"

namespace otstress {

namespace {

// `sorted` holds the losses, worst first. counts[r] says how many times the
// loss with rank r occurs. Walking down the ranks avoids sorting a resample.
CvarEstimate estimate_from_counts(std::span<const double> sorted,
                                  std::span<const std::size_t> counts, double beta) {
    const std::size_t n = sorted.size();
    const std::size_t rank = tail_size(n, beta).full + 1;  // floor(n * beta) + 1

    // v is the loss with that rank in the resample.
    std::size_t last = 0;
    std::size_t seen = counts[0];
    while (seen < rank) {
        ++last;
        seen += counts[last];
    }
    const double v = sorted[last];

    // Mean and mean square of the excess (L - v)+.
    double sum = 0.0;
    double sum_of_squares = 0.0;
    for (std::size_t r = 0; r < last; ++r) {
        const double excess = sorted[r] - v;
        const double times = static_cast<double>(counts[r]);
        sum += times * excess;
        sum_of_squares += times * excess * excess;
    }
    const double size = static_cast<double>(n);
    const double mean = sum / size;
    const double variance = std::max(0.0, sum_of_squares / size - mean * mean);
    return {v + mean / beta, std::sqrt(variance / size) / beta};
}

}  // namespace

StationaryResampler::StationaryResampler(std::size_t n, double mean_block, std::uint64_t seed)
    : n_(n), new_block_probability_(1.0 / mean_block), random_(seed) {}

// The standard library's distributions differ between compilers. Using the top
// 53 bits directly gives the same numbers everywhere.
double StationaryResampler::uniform() {
    return static_cast<double>(random_() >> 11) * 0x1.0p-53;
}

std::size_t StationaryResampler::next(bool first_of_resample) {
    if (first_of_resample || uniform() < new_block_probability_) {
        day_ = static_cast<std::size_t>(uniform() * static_cast<double>(n_));
    } else {
        day_ = day_ + 1 == n_ ? 0 : day_ + 1;  // the last day is followed by the first
    }
    return day_;
}

CvarEstimate estimate_cvar(std::span<const double> losses, double beta) {
    if (losses.empty() || !(beta > 0 && beta < 1)) {
        throw std::invalid_argument("losses must not be empty and beta must be between 0 and 1");
    }
    std::vector<double> sorted(losses.begin(), losses.end());
    std::sort(sorted.begin(), sorted.end(), std::greater<>());
    const std::vector<std::size_t> once(sorted.size(), 1);
    return estimate_from_counts(sorted, once, beta);
}

BootstrapResult bootstrap_cvar(std::span<const double> losses, double beta,
                               std::size_t resamples, double mean_block, std::uint64_t seed) {
    if (!(mean_block >= 1) || !std::isfinite(mean_block)) {
        throw std::invalid_argument("the mean block length must be at least 1");
    }
    BootstrapResult result;
    result.sample = estimate_cvar(losses, beta);

    // rank_of[day] is the position of that day's loss, worst first.
    const std::size_t n = losses.size();
    std::vector<std::size_t> by_loss(n);
    std::iota(by_loss.begin(), by_loss.end(), std::size_t{0});
    std::stable_sort(by_loss.begin(), by_loss.end(),
                     [&](std::size_t a, std::size_t b) { return losses[a] > losses[b]; });
    std::vector<std::size_t> rank_of(n);
    std::vector<double> sorted(n);
    for (std::size_t r = 0; r < n; ++r) {
        rank_of[by_loss[r]] = r;
        sorted[r] = losses[by_loss[r]];
    }

    StationaryResampler resampler(n, mean_block, seed);
    std::vector<std::size_t> counts(n);
    for (std::size_t b = 0; b < resamples; ++b) {
        std::fill(counts.begin(), counts.end(), std::size_t{0});
        for (std::size_t i = 0; i < n; ++i) {
            ++counts[rank_of[resampler.next(i == 0)]];
        }
        const CvarEstimate estimate = estimate_from_counts(sorted, counts, beta);
        if (estimate.standard_error > 0) {
            result.cvar.push_back(estimate.cvar);
            result.statistic.push_back((estimate.cvar - result.sample.cvar) /
                                       estimate.standard_error);
        } else {
            ++result.discarded;
        }
    }
    return result;
}

}  // namespace otstress
