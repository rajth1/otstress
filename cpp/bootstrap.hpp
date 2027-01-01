// Stationary bootstrap of CVaR, section 7 of docs/maths.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace otstress {

// CVaR of a sample, and a rough standard error for it.
struct CvarEstimate {
    double cvar = 0.0;
    double standard_error = 0.0;
};
CvarEstimate estimate_cvar(std::span<const double> losses, double beta);

// Draws the day numbers of one resample after another. Days come in blocks of
// random length, so that quiet and stormy periods stay together.
class StationaryResampler {
public:
    StationaryResampler(std::size_t n, double mean_block, std::uint64_t seed);
    std::size_t next(bool first_of_resample);

private:
    double uniform();  // in [0, 1)

    std::size_t n_;
    double new_block_probability_;
    std::size_t day_ = 0;
    std::mt19937_64 random_;
};

struct BootstrapResult {
    CvarEstimate sample;
    std::vector<double> cvar;       // one per resample that was kept
    std::vector<double> statistic;  // (resample cvar - sample cvar) / resample se
    std::size_t discarded = 0;      // resamples with a standard error of zero
};
BootstrapResult bootstrap_cvar(std::span<const double> losses, double beta,
                               std::size_t resamples, double mean_block, std::uint64_t seed);

}  // namespace otstress
