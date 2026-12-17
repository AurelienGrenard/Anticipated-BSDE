# From the MVA equation to Tables 1–4

[Paper on arXiv](https://arxiv.org/abs/2612.22065) · [Reproduction commands](../README.md) · [All four tables](results/tables.md)

We solve for the adjustment MVA = V − Vᵇˢ, with zero terminal condition.
The reported quantity is 100 × MVA₀ / V₀ᵇˢ. The future **loss** uses the
total option price, not just its adjustment.

## One backward step (Section 6.3)

Read [solve_direct](solvers.py) alongside equations (47)–(49).

1. [Simulate](simulation.py) the exact Black–Scholes transition on the time
   grid. For each run, reuse the paths across all equations and ES estimators.
2. Fit the conditional mean of the next MVA, equation (47a). The degree-two
   [Hermite basis](../hermite/regression.py) is evaluated at Wₜ/√t (a constant
   fit at time zero). The ridge penalty is 10⁻¹⁰.
3. At each spot x, evaluate the risk term using the total price at
   min(t + θ, T), from the fitted future MVA plus Black–Scholes, or the payoff
   at maturity. By cash invariance the ES of the shifted loss
   Vᵇˢ(t,x) − V_future is Vᵇˢ(t,x) + ES(−V_future | x).
4. With r = μ = R, add h × R times this risk term to the fitted conditional
   mean. Regress the updated MVA on the same Hermite basis. The resulting
   function can be evaluated at the off-path spots required by (48).

There are two Hermite fits in this direct update. There is no separate fit
of the quadrature ES and no need for (47b) at the paper rates.

[solve_proxy](solvers.py) implements the two non-anticipated equations
of Section 6.4. The nonlinear proxy needs the centered control regression
(47b) to reconstruct the total hedge. The linear proxy uses the analytic
Black–Scholes hedge. Neither proxy uses an ES estimator.

## Three ways to estimate conditional ES (Sections 6.1 and 7.2)

| Method | Conditional-risk calculation |
| --- | --- |
| [Gauss–Legendre](risk/quadrature.py) | 256 nodes on (0,1) mapped through the normal quantile. Sort the losses, not the spots. Average the worst 1% of the probability mass, splitting the last weight as in (45). |
| [VaR/ES learning](risk/learning.py) | One loss per outer path. At each positive date fit a single conditional quantile function across spots, freeze the hidden features and refit the output by least squares for ES. |
| [Nested MC](risk/nested.py) | At each positive date, 32,768 inner draws (16,384 antithetic pairs) at 2,048 selected outer spots. Fit the updated MVA on those spots only. |

At time zero all paths share one spot. Quadrature and nested MC evaluate
that spot once; learning takes the empirical ES across outer paths.
The estimators share [the same tail-mass convention](risk/common.py).
The choice changes the ES step, not the underlying equation.

## Inputs and outputs

[config.py](config.py) sets S₀ = K = 20, maturity 1, σ = 0.25, r = μ = R = 0.02
and α = 0.99. [problem.py](problem.py) defines the call and the butterfly
with strikes 18, 20 and 22. In the code, `margin_period` is θ in years;
`dt` is h = 1/N. The ratio θ/h must be an integer.

[paper.py](paper.py) specifies the products, grids, seeds and column order.
[run_campaign.py](run_campaign.py) generates the individual prices.
[tables.py](tables.py) converts these to percentages **before** averaging.
A displayed ± is a sample standard deviation across seeds, in percentage
points. It is neither a standard error nor an estimate of time-discretization bias.

The relative gaps in the text are 100 × (mean direct MVA / mean proxy MVA − 1).
For example, at N = 200 and θ = 0.02 the direct MVA is 14.7% lower for the
call and 5.5% higher for the butterfly than the nonlinear proxy. The tables
compare initial values; they do not measure the process error in Theorem 4.7.
