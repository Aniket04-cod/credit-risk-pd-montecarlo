"""Monte Carlo simulation of portfolio credit losses with a one-factor Gaussian copula (Vasicek model).

Each loan defaults when its asset value falls below a threshold set by its PD:
    asset_i = sqrt(rho) * Z + sqrt(1 - rho) * eps_i,   default if asset_i < Phi^-1(PD_i)
Z is the systematic (economy-wide) factor shared by all loans; eps_i is loan-specific.
Loss = sum over defaulted loans of EAD_i * LGD.

The analytical Basel IRB capital formula (asymptotic single risk factor model) is computed
next to the simulation as a cross-check: for a large, granular portfolio the simulated
99.9% loss quantile should land close to EL + IRB capital.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

# Basel asset correlation for qualifying revolving retail exposures (credit cards).
RHO_REVOLVING_RETAIL = 0.04
# Basel foundation-IRB LGD for senior unsecured exposures; used here as a simple assumption.
LGD_DEFAULT = 0.45
# Credit conversion factor applied to the undrawn part of the limit (assumption).
CCF_DEFAULT = 0.75


def exposure_at_default(limit: np.ndarray, balance: np.ndarray, ccf: float = CCF_DEFAULT) -> np.ndarray:
    """EAD = drawn balance + CCF * undrawn limit."""
    drawn = np.clip(balance, 0, None)
    undrawn = np.clip(limit - drawn, 0, None)
    return drawn + ccf * undrawn


@dataclass
class LossResult:
    losses: np.ndarray
    expected_loss_analytical: float
    expected_loss_simulated: float
    var_99: float
    var_999: float
    es_999: float
    irb_capital: float

    def summary(self) -> dict:
        return {
            "expected_loss_analytical": self.expected_loss_analytical,
            "expected_loss_simulated": self.expected_loss_simulated,
            "var_99": self.var_99,
            "var_99_9": self.var_999,
            "expected_shortfall_99_9": self.es_999,
            "unexpected_loss_99_9": self.var_999 - self.expected_loss_simulated,
            "irb_capital_analytical": self.irb_capital,
            "el_plus_irb_capital": self.expected_loss_analytical + self.irb_capital,
            "n_scenarios": int(len(self.losses)),
        }


def irb_capital(pd_: np.ndarray, ead: np.ndarray, lgd: float, rho: float, q: float = 0.999) -> float:
    """Basel IRB unexpected-loss capital (without maturity adjustment, as for retail)."""
    pd_ = np.clip(pd_, 1e-6, 1 - 1e-6)
    conditional_pd = norm.cdf((norm.ppf(pd_) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))
    return float(np.sum(ead * lgd * (conditional_pd - pd_)))


def simulate_losses(
    pd_: np.ndarray,
    ead: np.ndarray,
    lgd: float = LGD_DEFAULT,
    rho: float = RHO_REVOLVING_RETAIL,
    n_scenarios: int = 20_000,
    chunk: int = 500,
    seed: int = 7,
) -> LossResult:
    """Simulate the portfolio loss distribution in chunks of scenarios to keep memory low."""
    rng = np.random.default_rng(seed)
    pd_ = np.clip(np.asarray(pd_, dtype=float), 1e-6, 1 - 1e-6)
    ead = np.asarray(ead, dtype=float)
    threshold = norm.ppf(pd_)
    exposure_loss = ead * lgd

    losses = np.empty(n_scenarios)
    for start in range(0, n_scenarios, chunk):
        size = min(chunk, n_scenarios - start)
        z = rng.standard_normal((size, 1))
        eps = rng.standard_normal((size, len(pd_)))
        assets = np.sqrt(rho) * z + np.sqrt(1 - rho) * eps
        defaults = assets < threshold
        losses[start : start + size] = defaults @ exposure_loss

    var_99, var_999 = np.quantile(losses, [0.99, 0.999])
    tail = losses[losses >= var_999]
    return LossResult(
        losses=losses,
        expected_loss_analytical=float(np.sum(pd_ * exposure_loss)),
        expected_loss_simulated=float(losses.mean()),
        var_99=float(var_99),
        var_999=float(var_999),
        es_999=float(tail.mean()),
        irb_capital=irb_capital(pd_, ead, lgd, rho),
    )
