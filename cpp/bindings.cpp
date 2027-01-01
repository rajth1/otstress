// The only file that knows about Python. It turns NumPy arrays into spans,
// calls the solver, and turns vectors back into NumPy arrays.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bootstrap.hpp"
#include "solver.hpp"

namespace py = pybind11;

// Accept any numeric array and convert it to contiguous rows of doubles.
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {

std::span<const double> view(const Array& array) {
    return {array.data(), static_cast<std::size_t>(array.size())};
}

py::array_t<double> to_numpy(const std::vector<double>& values) {
    return py::array_t<double>(static_cast<py::ssize_t>(values.size()), values.data());
}

// Keeps the arrays alive for as long as the solver points at them.
struct PySolver {
    Array returns, weights, scale, lower, upper;
    otstress::Solver solver;

    PySolver(Array returns_, Array weights_, Array scale_, Array lower_, Array upper_,
             double beta, int p)
        : returns(std::move(returns_)),
          weights(std::move(weights_)),
          scale(std::move(scale_)),
          lower(std::move(lower_)),
          upper(std::move(upper_)),
          solver(make_problem(beta, p)) {}

    otstress::Problem make_problem(double beta, int p) const {
        if (returns.ndim() != 2) {
            throw std::invalid_argument("returns must be a two-dimensional array");
        }
        otstress::Problem problem;
        problem.n = static_cast<std::size_t>(returns.shape(0));
        problem.d = static_cast<std::size_t>(returns.shape(1));
        problem.returns = view(returns);
        problem.weights = view(weights);
        problem.scale = view(scale);
        problem.lower = view(lower);
        problem.upper = view(upper);
        problem.beta = beta;
        problem.p = p;
        return problem;
    }
};

const char* name(otstress::SolveStatus status) {
    switch (status) {
        case otstress::SolveStatus::nominal: return "nominal";
        case otstress::SolveStatus::interior: return "interior";
        case otstress::SolveStatus::saturated: return "saturated";
    }
    return "unknown";
}

const char* name(otstress::BreachStatus status) {
    switch (status) {
        case otstress::BreachStatus::reached: return "reached";
        case otstress::BreachStatus::already_breached: return "already_breached";
        case otstress::BreachStatus::unreachable: return "unreachable";
    }
    return "unknown";
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of otstress";

    m.def(
        "cvar", [](const Array& losses, double beta) { return otstress::cvar(view(losses), beta); },
        py::arg("losses"), py::arg("beta"));

    m.def(
        "bootstrap_cvar",
        [](const Array& losses, double beta, std::size_t resamples, double mean_block,
           std::uint64_t seed) {
            otstress::BootstrapResult result;
            {
                py::gil_scoped_release release;
                result = otstress::bootstrap_cvar(view(losses), beta, resamples, mean_block, seed);
            }
            py::dict out;
            out["sample_cvar"] = result.sample.cvar;
            out["sample_se"] = result.sample.standard_error;
            out["cvar"] = to_numpy(result.cvar);
            out["statistic"] = to_numpy(result.statistic);
            out["discarded"] = result.discarded;
            return out;
        },
        py::arg("losses"), py::arg("beta"), py::arg("resamples"), py::arg("mean_block"),
        py::arg("seed"));

    // The days behind each resample, so that tests can repeat the sums.
    m.def(
        "bootstrap_days",
        [](std::size_t n, std::size_t resamples, double mean_block, std::uint64_t seed) {
            otstress::StationaryResampler resampler(n, mean_block, seed);
            std::vector<std::vector<std::size_t>> days(resamples, std::vector<std::size_t>(n));
            for (auto& resample : days) {
                for (std::size_t i = 0; i < n; ++i) {
                    resample[i] = resampler.next(i == 0);
                }
            }
            return days;
        },
        py::arg("n"), py::arg("resamples"), py::arg("mean_block"), py::arg("seed"));

    py::class_<PySolver>(m, "Solver")
        .def(py::init<Array, Array, Array, Array, Array, double, int>(), py::arg("returns"),
             py::arg("weights"), py::arg("scale"), py::arg("lower"), py::arg("upper"),
             py::arg("beta"), py::arg("p"))
        .def_property_readonly("plain_cvar", [](const PySolver& s) { return s.solver.plain_cvar(); })
        .def_property_readonly("dual_norm", [](const PySolver& s) { return s.solver.dual_norm(); })
        .def_property_readonly("corner_loss",
                               [](const PySolver& s) { return s.solver.corner_loss(); })
        .def("uncapped_value",
             [](const PySolver& s, double eps) { return s.solver.uncapped_value(eps); })
        .def("uncapped_breach",
             [](const PySolver& s, double limit) { return s.solver.uncapped_breach(limit); })
        .def("solve",
             [](PySolver& s, double eps) {
                 otstress::WorstCase result;
                 {
                     py::gil_scoped_release release;
                     result = s.solver.solve(eps);
                 }
                 py::dict out;
                 out["status"] = name(result.status);
                 out["value"] = result.value;
                 out["upper_bound"] = result.upper_bound;
                 out["cost"] = result.cost;
                 out["q"] = to_numpy(result.q);
                 out["t"] = to_numpy(result.t).reshape({s.returns.shape(0), s.returns.shape(1)});
                 return out;
             })
        .def("sweep",
             [](PySolver& s, const Array& radii) {
                 std::vector<double> values;
                 {
                     py::gil_scoped_release release;
                     values = s.solver.sweep(view(radii));
                 }
                 return to_numpy(values);
             })
        .def("breach", [](PySolver& s, double limit) {
            otstress::Breach result;
            {
                py::gil_scoped_release release;
                result = s.solver.breach(limit);
            }
            return py::make_tuple(name(result.status), result.radius);
        });
}
