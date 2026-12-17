# Section 7 — MVA as a percentage of the Black–Scholes price

Tables 1–2: ten seeds. Tables 3–4: three seeds at N = 200. ± denotes a sample SD in percentage points. Article rows are approximate.

## Table 1. ATM call

| N | MVA ABSDE | Nonlinear proxy | Linear proxy |
| --- | ---: | ---: | ---: |
| 50 | 0.861560 ± 1.31 × 10^-3 | 1.010607 ± 1.32 × 10^-3 | 1.007173 ± 1.32 × 10^-3 |
| 100 | 0.859312 ± 9.07 × 10^-4 | 1.007756 ± 9.32 × 10^-4 | 1.004309 ± 9.30 × 10^-4 |
| 200 | 0.858423 ± 1.10 × 10^-3 | 1.006538 ± 1.14 × 10^-3 | 1.003083 ± 1.14 × 10^-3 |
| Article | – | ≈ 1.00 | ≈ 1.06 |

## Table 2. ATM butterfly

| N | MVA ABSDE | Nonlinear proxy | Linear proxy |
| --- | ---: | ---: | ---: |
| 50 | 0.765830 ± 7.52 × 10^-4 | 0.724722 ± 6.56 × 10^-4 | 0.723675 ± 6.56 × 10^-4 |
| 100 | 0.773317 ± 6.21 × 10^-4 | 0.732213 ± 5.26 × 10^-4 | 0.731134 ± 5.27 × 10^-4 |
| 200 | 0.775954 ± 4.33 × 10^-4 | 0.735188 ± 2.07 × 10^-4 | 0.734097 ± 2.07 × 10^-4 |
| Article | – | ≈ 0.70 | ≈ 0.70 |

## Table 3. Larger margin periods

| Product | θ | Direct MVA ABSDE | Nonlinear proxy | Linear proxy |
| --- | ---: | ---: | ---: | ---: |
| Call | 0.02 | 0.8586 | 1.0066 | 1.0032 |
| Call | 0.10 | 1.5177 | 2.2000 | 2.1836 |
| Call | 0.50 | 1.8903 | 4.2725 | 4.2114 |
| Butterfly | 0.02 | 0.7756 | 0.7352 | 0.7341 |
| Butterfly | 0.10 | 1.4921 | 1.5059 | 1.5016 |
| Butterfly | 0.50 | 2.0144 | 2.4681 | 2.4592 |

## Table 4. Changing the ES estimator

| Product | θ | Gauss–Legendre | VaR/ES learning | Nested MC |
| --- | ---: | ---: | ---: | ---: |
| Call | 0.02 | 0.8586 ± 0.0015 | 0.8607 ± 0.0026 | 0.8594 ± 0.0012 |
| Call | 0.10 | 1.5177 ± 0.0030 | 1.5235 ± 0.0054 | 1.5186 ± 0.0041 |
| Call | 0.50 | 1.8903 ± 0.0042 | 1.9207 ± 0.0148 | 1.8910 ± 0.0073 |
| Butterfly | 0.02 | 0.7756 ± 0.0003 | 0.7858 ± 0.0041 | 0.7778 ± 0.0078 |
| Butterfly | 0.10 | 1.4921 ± 0.0008 | 1.5090 ± 0.0015 | 1.4955 ± 0.0145 |
| Butterfly | 0.50 | 2.0144 ± 0.0010 | 2.0746 ± 0.0117 | 2.0173 ± 0.0174 |
