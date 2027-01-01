// The only file that knows about Python.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <vector>

#include "solver.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of otstress";
    m.def("portfolio_loss",
          [](const std::vector<double>& returns, const std::vector<double>& weights) {
              return otstress::portfolio_loss(returns, weights);
          });
}
