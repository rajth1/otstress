// The numerical core of otstress. No Python types appear here.
#pragma once

#include <span>

namespace otstress {

// Loss of one scenario: L = -(w . x). Positive numbers are losses.
double portfolio_loss(std::span<const double> returns, std::span<const double> weights);

}  // namespace otstress
