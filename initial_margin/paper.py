"""Experimental design of Tables 1–4 and the time-refinement check (Section 7)."""

from dataclasses import dataclass

PRODUCTS = ("call", "butterfly")
HORIZONS = (0.02, 0.10, 0.50)
GRIDS = (50, 100, 200)
PROXIES = ("quadrature", "nonlinear", "linear")
ESTIMATORS = ("quadrature", "learning", "nested_mc")

# Published *prices*, not MVA percentages: Agarwal et al. (2019), Remark 4.1
# and Tables 1, 3 and 5. The order is nonlinear, linear.
ARTICLE_PRICES = {"call": (2.1959, 2.1971), "butterfly": (0.3112, 0.3112)}


@dataclass(frozen=True)
class Case:
    """Identify a single common-path run, including its set of equations."""

    study: str
    product: str
    steps: int
    theta: float
    seed: int

    @property
    def methods(self) -> tuple[str, ...]:
        """Tables 3 and 4 share the same direct quadrature fit."""
        if self.study in ("horizons", "smoke"):
            return (*PROXIES, "learning", "nested_mc")
        return PROXIES


def paper_cases() -> list[Case]:
    """Keep the ten-seed and three-seed studies separate, even at theta = 0.02."""
    baseline = [Case("baseline", p, n, 0.02, seed)
                for p in PRODUCTS for n in GRIDS for seed in range(42, 52)]
    horizons = [Case("horizons", p, 200, theta, seed)
                for p in PRODUCTS for theta in HORIZONS for seed in range(42, 45)]
    refinement = [Case("refinement", p, 400, theta, 42)
                  for p in PRODUCTS for theta in (0.10, 0.50)]
    return baseline + horizons + refinement
