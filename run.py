"""Train and validate the PD models, then simulate portfolio losses on the test portfolio.

Usage:
    python run.py --data data/default_of_credit_card_clients.xls
    python run.py --synthetic          # quick demo; numbers are meaningless
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent / "src"))

from credit_risk.data import load_raw, make_synthetic, prepare  # noqa: E402
from credit_risk.models import SEED, logistic_model, tree_model  # noqa: E402
from credit_risk.montecarlo import exposure_at_default, simulate_losses  # noqa: E402
from credit_risk.validation import calibration_table, validation_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Path to the UCI .xls or Kaggle .csv file")
    source.add_argument("--synthetic", action="store_true", help="Use generated data (demo only)")
    parser.add_argument("--scenarios", type=int, default=20_000)
    parser.add_argument("--out", default="reports")
    args = parser.parse_args()

    raw = make_synthetic() if args.synthetic else load_raw(args.data)
    X, y = prepare(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=SEED
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results: dict = {"data": "synthetic" if args.synthetic else str(args.data), "n_train": len(X_train), "n_test": len(X_test)}
    fig, ax = plt.subplots(figsize=(5, 5))
    best_name, best_auc, best_pd = None, -1.0, None

    for name, search in [("logistic_regression", logistic_model()), ("decision_tree", tree_model())]:
        search.fit(X_train, y_train)
        p_train = search.predict_proba(X_train)[:, 1]
        p_test = search.predict_proba(X_test)[:, 1]
        report = validation_report(y_test.to_numpy(), p_test, p_train)
        report["best_params"] = search.best_params_
        report["cv_auc"] = float(search.best_score_)
        results[name] = report
        cal = calibration_table(y_test.to_numpy(), p_test)
        ax.plot(cal["predicted_pd"], cal["observed_dr"], marker="o", label=name)
        if report["auc"] > best_auc:
            best_name, best_auc, best_pd = name, report["auc"], p_test

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("Mean predicted PD (decile)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on the test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=120)

    # Monte Carlo on the test portfolio, using PDs from the better model.
    test_rows = raw.loc[X_test.index]
    ead = exposure_at_default(test_rows["LIMIT_BAL"].to_numpy(), test_rows["BILL_AMT1"].to_numpy())
    loss = simulate_losses(best_pd, ead, n_scenarios=args.scenarios)
    results["monte_carlo"] = {"pd_model": best_name, "portfolio_size": len(ead), "total_ead": float(ead.sum()), **loss.summary()}

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(loss.losses, bins=100)
    for value, label in [(loss.expected_loss_simulated, "EL"), (loss.var_999, "VaR 99.9%")]:
        ax.axvline(value, linestyle="--")
        ax.text(value, ax.get_ylim()[1] * 0.9, label, rotation=90, va="top")
    ax.set_xlabel("Portfolio loss")
    ax.set_ylabel("Scenarios")
    ax.set_title("Simulated loss distribution")
    fig.tight_layout()
    fig.savefig(out / "loss_distribution.png", dpi=120)

    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
