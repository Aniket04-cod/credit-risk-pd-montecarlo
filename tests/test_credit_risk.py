import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from credit_risk.data import CATEGORICAL, NUMERIC, make_synthetic, prepare  # noqa: E402
from credit_risk.montecarlo import exposure_at_default, irb_capital, simulate_losses  # noqa: E402
from credit_risk.validation import hosmer_lemeshow, ks_statistic, psi  # noqa: E402


def test_prepare_returns_expected_columns_and_no_sex():
    X, y = prepare(make_synthetic(2_000))
    assert list(X.columns) == NUMERIC + CATEGORICAL
    assert "SEX" not in X.columns
    assert set(y.unique()) <= {0, 1}


def test_ead_never_below_drawn_balance():
    ead = exposure_at_default(np.array([100.0, 100.0]), np.array([40.0, 150.0]))
    assert np.allclose(ead, [40 + 0.75 * 60, 150])


def test_simulated_expected_loss_matches_analytical():
    rng = np.random.default_rng(1)
    pd_ = rng.uniform(0.01, 0.2, 3_000)
    ead = rng.uniform(1_000, 50_000, 3_000)
    result = simulate_losses(pd_, ead, n_scenarios=4_000, seed=3)
    assert abs(result.expected_loss_simulated / result.expected_loss_analytical - 1) < 0.02


def test_tail_quantile_close_to_irb_for_granular_portfolio():
    pd_ = np.full(5_000, 0.05)
    ead = np.full(5_000, 10_000.0)
    result = simulate_losses(pd_, ead, n_scenarios=20_000, seed=5)
    asrf = result.expected_loss_analytical + irb_capital(pd_, ead, 0.45, 0.04)
    assert abs(result.var_999 / asrf - 1) < 0.1


def test_validation_helpers_behave():
    y = np.array([0, 0, 1, 1] * 250)
    p = np.where(y == 1, 0.8, 0.2) + np.random.default_rng(0).normal(0, 0.01, 1_000)
    assert ks_statistic(y, p) > 0.9
    assert psi(p, p) < 1e-6
    _, p_value = hosmer_lemeshow(y, np.clip(p, 0.01, 0.99))
    assert 0 <= p_value <= 1
