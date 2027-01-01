# C++ walkthrough

The C++ code does the repeated numerical work. Python reads files, checks input and writes reports.

| File | Contents |
|---|---|
| `cpp/solver.hpp`, `solver.cpp` | Worst case, breach search and sweeps |
| `cpp/bootstrap.hpp`, `bootstrap.cpp` | The resampling loop behind `calibrate` |
| `cpp/bindings.cpp` | The only file that knows about Python |

Names follow the [maths note](maths.md): `q`, `t`, `mu`, `beta`, `eps`.

## One solve, step by step

Take `test.worst(0.01)` in Python.

1. **Setup.** Creating a `StressTest` builds one `Solver`. Its constructor checks the input and
   computes what does not depend on the radius: each scenario's loss, the room `c_ij` before a bound,
   the dual norm, and the loss in the worst corner. Many radii can then reuse it.
2. **Into C++.** `bindings.cpp` passes the radius to `Solver::solve` and releases Python's global
   lock, so other Python threads can run.
3. **Easy cases.** `solve` returns early if the radius is zero, or if the tail can afford to go all the
   way to the worst corner.
4. **The price.** Otherwise it searches for `mu`, the price of one unit of transport cost. For a given
   price, `respond(mu)` finds each asset's best move with `best_move`, scores every scenario, and picks
   the worst `beta` of probability with `find_tail`. If that tail costs more than the budget, the price
   was too low. Bisection repeats this, about 50 times, until two neighbouring floating-point numbers
   are left.
5. **Recovery.** `add_solution` mixes the solutions at both prices so that the budget is met. While
   mixing, `result.t` holds probability times move, because that is what may be averaged. `finish`
   divides it back and measures the value and cost of the distribution that is returned.
6. **Check.** `finish` compares that value with the upper bound from the dual. If they disagree by more
   than one part in a billion, it throws an error instead of returning a doubtful number.

The breach search calls `solve` in a second bisection, this time over the radius.

## Why these data structures

- **One flat `std::vector<double>` for each table.** Entry `(i, j)` is at `i * d + j`. All numbers sit
  next to each other, which suits the processor's cache, and NumPy stores them the same way.
- **`std::span` for input.** A span is a pointer and a length. The solver reads NumPy's memory without
  copying it. The `PySolver` struct in the bindings keeps the arrays alive while the solver uses them.
- **`std::nth_element` instead of a sort.** The tail needs the worst scenarios, not their order. This
  takes time proportional to `n` on average, where a sort takes `n log n`.
- **Reused scratch vectors.** `respond` runs dozens of times per solve. Its work arrays are members of
  `Solver`, so they are allocated once.
- **Counts instead of resampled data.** The bootstrap sorts the losses once. Each resample only counts
  how often each rank was drawn, then walks down from the worst.

## Five interview questions

**1. Why bisection and not a general optimiser?**
The problem has `n(d + 1)` unknowns, but its dual has one, the price `mu`. The cost falls as the price
rises, so bisection cannot miss. It needs no library and gives answers to rounding error, where the
general conic solver used in the tests stops at a looser tolerance.

**2. How do you know an answer is right?**
Each solve produces a real distribution, which is a lower bound, and a dual value, which is an upper
bound. They must agree. The tests also compare with a linear solver, a conic solver, a separate NumPy
version, and a transport plan on a grid that does not use the derivation.

**3. What happens with infinities?**
A missing cap is stored as infinity, so the room is infinite too. The code never multiplies infinity by
zero: with `p = 1` an unbounded asset moves only through the separate step 4, and with `p = 2` the
minimum of a finite move and infinity is finite. That is also why the build does not use `-ffast-math`,
which lets the compiler assume infinities never occur.

**4. Is the C++ needed?**
Not for one small solve. NumPy takes about 2 ms for 277 scenarios and 19 assets, and C++ is about 5
times faster. It matters when solves repeat: the breach search, sweeps, and the coverage study, which
runs 20 million resamples. See the [benchmarks](benchmarks.md).

**5. Why write your own random numbers mapping?**
The C++ standard fixes the output of `std::mt19937_64`, but not of `std::uniform_int_distribution`, so
compilers may differ. Taking the top 53 bits gives the same resamples everywhere for the same seed.

## Trying it

```sh
pip install . -C cmake.define.OTSTRESS_WERROR=ON     # warnings become errors
pip install . -C cmake.define.OTSTRESS_SANITIZE=ON   # memory and arithmetic checks
```

The sanitizer build needs extra environment variables to load into Python. The `sanitizers` job in
`.github/workflows/ci.yml` shows them.
