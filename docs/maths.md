# Maths note

The code refers to the section numbers below. The proofs are short and self-contained. Section 8
says how the results were checked.

## 1. Setup

Scenarios $x_1,\dots,x_n \in \mathbb{R}^d$ are observed return vectors, each with probability $1/n$.
Together they form the empirical distribution $P$. The portfolio weights are $w$, and the loss is
$L = -w\cdot x$, so positive numbers are losses. Asset $j$ has a fixed scale $s_j > 0$.

**CVaR** at tail probability $\beta$ (0.05 for 95% CVaR) is the mean of the worst $\beta$ of
probability. Two equivalent forms are used:

$$
\mathrm{CVaR}_\beta(L) = \min_\tau\; \tau + \tfrac1\beta\, \mathbb{E}(L-\tau)_+
= \max\{\mathbb{E}[ZL] : 0 \le Z \le 1/\beta,\ \mathbb{E}Z = 1\}.
$$

If $n\beta$ is not a whole number, the scenario on the boundary counts in part.

**Distance.** $W_p(Q,P) = \left(\min \mathbb{E}\|x'-x\|^p\right)^{1/p}$, over all joint distributions of
$x' \sim Q$ and $x \sim P$. The ball of radius $\varepsilon$ holds every $Q$ with
$W_p(Q,P) \le \varepsilon$. Two pairs of order and norm are supported:

| Order | Norm of a shift $\delta$ | Dual norm of $w$ |
|---|---|---|
| $p=1$ | $\sum_j \lvert\delta_j\rvert / s_j$ | $\max_j \lvert w_j\rvert s_j$ |
| $p=2$ | $\sqrt{\sum_j (\delta_j/s_j)^2}$ | $\sqrt{\sum_j (w_j s_j)^2}$ |

The dual norm is the most the loss can change per unit of shift: $|w\cdot\delta| \le \|w\|_*\|\delta\|$,
with equality in some direction.

## 2. Without bounds on returns

**Worst-case CVaR**, for $p = 1, 2$:

$$
\max_{W_p(Q,P)\le\varepsilon} \mathrm{CVaR}_\beta = \mathrm{CVaR}_\beta(L) + \varepsilon\,\beta^{-1/p}\,\|w\|_* .
$$

*It cannot be larger.* Take $Q$ in the ball, joined with $P$ at cost at most $\varepsilon^p$. Write $L'$
for the loss under $Q$ and let $Z'$ attain its CVaR. Then
$\mathbb{E}[Z'L'] = \mathbb{E}[Z'L] + \mathbb{E}[Z'(L'-L)]$. The first term is at most
$\mathrm{CVaR}_\beta(L)$, because $\mathbb{E}[Z' \mid x]$ is allowed in the maximum above. By Hölder's
inequality the second is at most $\|Z'\|_q\,\|L'-L\|_p$ with $1/p+1/q=1$. Since $0\le Z'\le1/\beta$ and
$\mathbb{E}Z'=1$, we have $\|Z'\|_q \le \beta^{-1/p}$. And $\|L'-L\|_p \le \|w\|_*\,\varepsilon$.

*It is reached.* Move the worst $\beta$ of probability by $\varepsilon\beta^{-1/p}$ in the most harmful
unit direction. The cost is $\beta(\varepsilon\beta^{-1/p})^p=\varepsilon^p$, and the tail loss rises by
$\varepsilon\beta^{-1/p}\|w\|_*$. $\square$

**Worst-case volatility**, for $p = 2$: $\ \mathrm{sd}(L) + \varepsilon\|w\|_*$, with the population
standard deviation.

*Proof.* The standard deviation obeys the triangle inequality and is at most the root mean square, so
$\mathrm{sd}(L') \le \mathrm{sd}(L) + \|L'-L\|_2 \le \mathrm{sd}(L)+\varepsilon\|w\|_*$. If
$\mathrm{sd}(L)>0$, shifting scenario $i$ by $\varepsilon(L_i-\mathbb{E}L)/\mathrm{sd}(L)$ in the most
harmful unit direction costs $\varepsilon^2$ and gives equality. $\square$

For $p=1$ and $w \ne 0$ it is **infinite** for any $\varepsilon>0$: probability $m$ can move a distance
$\varepsilon/m$, which adds variance of order $\varepsilon^2/m$, and $m$ can be as small as we like.

## 3. With bounds on returns

Now every return must stay in $[a_j,b_j]$, as must every observed return. The harmful direction is
down for long positions and up for short ones. The room left is
$c_{ij}=x_{ij}-a_j$ if $w_j>0$, $\ b_j-x_{ij}$ if $w_j<0$, and $0$ if $w_j=0$.

Let $q_i$ be the probability taken from scenario $i$ into the tail and $t_{ij}$ its harmful move. The
worst-case CVaR is

$$
\max_{q,t}\ \tfrac1\beta\sum_i q_i\Big(L_i+\sum_j|w_j|t_{ij}\Big)
\quad\text{s.t.}\quad \sum_i q_i\,\mathrm{cost}_i\le\varepsilon^p,\quad \sum_i q_i=\beta,\quad
0\le q_i\le\tfrac1n,\quad 0\le t_{ij}\le c_{ij},
$$

with $\mathrm{cost}_i=\sum_j t_{ij}/s_j$ for $p=1$ and $\sum_j(t_{ij}/s_j)^2$ for $p=2$.

*Why this is enough.* CVaR is the largest average loss over ways to choose $\beta$ of probability, so
only the chosen part matters, and the rest may stay where it is at no cost. Moving an asset in the
harmless direction costs something and gains nothing. If one scenario's tail probability moved to
several places, replacing them by their average keeps the average loss, stays within the bounds, and
does not cost more, because the cost is convex. Conversely, every feasible $(q,t)$ describes a real
distribution in the ball, whose CVaR is at least the objective. $\square$

In the variables $(q,\ z=qt)$ the problem is convex: linear for $p=1$, conic for $p=2$. So two solutions
may be **mixed**, by averaging $q$ and $z$.

## 4. Algorithm

Put a price $\mu\ge0$ on transport cost. Each asset can then be treated alone:

- $p=1$: $t_{ij}=c_{ij}$ if $|w_j|s_j>\mu$, otherwise $0$.
- $p=2$: $t_{ij}=\min\big(|w_j|s_j^2/(2\mu),\ c_{ij}\big)$.

With the score $S_i(\mu)=L_i+\sum_j|w_j|t_{ij}-\mu\,\mathrm{cost}_i$, the worst case equals

$$
\min_{\mu\ge0}\ \frac{\mu\,\varepsilon^p}{\beta}+\mathrm{CVaR}_\beta\big(S(\mu)\big).
$$

For any $\mu$ this is an upper bound, because $\varepsilon^p-\sum q_i\mathrm{cost}_i\ge0$. Equality at
the best $\mu$ is strong duality, which holds because the problem is convex and $t=0$ leaves budget
unspent. The cost of the best response falls as $\mu$ rises, so bisection finds the price at which the
budget is just spent.

1. If $\varepsilon=0$ or $w=0$, return the plain CVaR.
2. **Saturation.** If every relevant bound is finite and the cheapest $\beta$ of probability can reach
   the worst corner within the budget, the answer is the corner loss. It is the same for every
   scenario.
3. **Bracket.** For $p=1$, $\mu$ lies below $\max_j|w_j|s_j$, where nothing moves, and not below the
   largest $|w_j|s_j$ of an asset without a bound. For $p=2$ it lies between 0 and
   $\sqrt\beta\,\|w\|_*/(2\varepsilon)$, where the cost is at most $\varepsilon^2$ even without bounds.
4. **Unbounded asset, $p=1$.** If the cost at the lower end is within budget, spend the rest on that
   asset. Each unit of cost adds $\mu$ of loss.
5. Bisect until the bracket cannot shrink in floating point.
6. **Mix** the solutions at both ends so that the budget is met. For $p=1$ this is essential, because
   moves are all or nothing and one price usually misses the budget.
7. Return the value of the recovered distribution and the upper bound. If they differ by more than
   $10^{-9}\max(1,|\text{value}|)$, raise an error.

So each answer comes with a distribution that reaches it and a bound that nothing in the ball exceeds.

Worst-case volatility with bounds is not solved. The formula of section 2 is then an upper bound.

## 5. Reverse stress test

The worst-case CVaR is a concave function of the budget $\varepsilon^p$ and never falls. It therefore
rises strictly until saturation, and the smallest radius that reaches a limit $\ell$ is well defined.
Without bounds it is

$$
\varepsilon^*=\beta^{1/p}\,\frac{\ell-\mathrm{CVaR}_\beta(L)}{\|w\|_*},
$$

or 0 if the limit is already reached. Bounds only lower the worst case, so with bounds
$\varepsilon^*$ is a lower bound. The code starts there, doubles until the limit is reached and then
bisects. If the corner loss is below the limit, no radius reaches it.

## 6. Scenarios and contributions

Asset $j$ contributes $\frac1\beta\sum_i q_i(-w_j)(\text{shifted return of } j)$. The contributions add
up to the worst-case CVaR. The worst-case distribution is not always unique, so neither are they.

Without binding bounds, each tail day moves by a vector of size $\varepsilon\beta^{-1/p}$. For $p=2$ and
unit scales, asset $j$ moves by $\varepsilon\beta^{-1/2}|w_j|/\|w\|_*$, in proportion to its weight. For
$p=1$ and unit scales, only the assets with the largest $|w_j|$ move.

## 7. Calibrating the radius

Confidence radii for the whole return distribution are far too wide with many assets and a short
history. The suggested radius covers sampling error in this portfolio's CVaR only.

1. Let $c$ be the CVaR of the data, $v$ the loss ranked $\lfloor n\beta\rfloor+1$ from the top, and
   $se=\sqrt{\mathrm{Var}((L-v)_+)/n}\,/\beta$.
2. Draw stationary-bootstrap resamples: circular, with blocks of geometric length and mean
   $\max(1,\mathrm{round}(n^{1/3}))$.
3. For each, compute $T=(c_{\text{resample}}-c)/se_{\text{resample}}$. Discard those with $se=0$, and
   stop if they exceed 5%.
4. At level $1-\eta$, the upper bound is $U=\max(c,\ c-\mathrm{quantile}_\eta(T)\cdot se)$.
5. The suggested radius is the breach radius of the limit $U$.

**This is approximate and covers less often than its nominal level.** The
[coverage table](benchmarks.md#coverage) gives the measured rates. It is for a fixed portfolio, and not
valid after choosing weights on the same data.

## 8. What was checked

Verified numerically by the test suite:

| Check | Tolerance |
|---|---|
| 144 known answers | 1e-10 |
| 1,000 random problems against a separate NumPy solver | 1e-10 relative |
| Random problems against a linear solver ($p=1$) and a conic solver ($p=2$) | 1e-8 and 1e-5 |
| A full transport plan on a grid, which assumes nothing from section 3 | 1e-8 for $p=1$; grid spacing for $p=2$ |
| Everything recomputed from the scenario table | 1e-9 |
| `worst(breach(limit)) = limit` | 1e-9 |

The proofs above have not been reviewed by a second person.

## 9. Sources

Related work on the same ideas. Titles and authors were checked, but **the full texts were not
consulted for this note**, so no theorem numbers are given.

- P. Mohajerin Esfahani and D. Kuhn, [data-driven distributionally robust optimisation with the Wasserstein metric](https://arxiv.org/abs/1505.05116)
- J. Blanchet and K. Murthy, [distributional model risk via optimal transport](https://arxiv.org/abs/1604.01446)
- R. Gao and A. Kleywegt, [distributionally robust optimisation with Wasserstein distance](https://arxiv.org/abs/1604.02199)
- J. Blanchet, L. Chen and X. Y. Zhou, [robust mean-variance selection with Wasserstein distances](https://arxiv.org/abs/1802.04885)
- D. Kuhn, S. Shafiee and W. Wiesemann, [a survey of distributionally robust optimisation](https://arxiv.org/abs/2411.02549)
- D. Wozabal (2014), [robustifying convex risk measures for linear portfolios](https://doi.org/10.1287/opre.2014.1323)
- R. T. Rockafellar and S. Uryasev (2002), [CVaR for general loss distributions](https://doi.org/10.1016/S0378-4266(02)00271-6)
- S. Pesenti (2022), [reverse sensitivity analysis](https://doi.org/10.3390/risks10070141)
- S. Pesenti and others (2021), [the SWIM package](https://doi.org/10.1017/S1748499521000130)
- D. Politis and J. Romano (1994), the stationary bootstrap. Cited from memory, not verified.
