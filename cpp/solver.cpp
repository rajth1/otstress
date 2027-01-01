#include "solver.hpp"

#include <cstddef>
#include <stdexcept>

namespace otstress {

double portfolio_loss(std::span<const double> returns, std::span<const double> weights) {
    if (returns.size() != weights.size()) {
        throw std::invalid_argument("returns and weights must have the same length");
    }
    double loss = 0.0;
    for (std::size_t j = 0; j < returns.size(); ++j) {
        loss -= weights[j] * returns[j];
    }
    return loss;
}

}  // namespace otstress
