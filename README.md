# Credit-risk PD models and Monte Carlo portfolio losses

Probability-of-default (PD) models for credit-card clients, validated the way a bank's model validation team would check them, followed by a Monte Carlo simulation of portfolio credit losses that is cross-checked against the Basel IRB formula.

## What it does

1. **Data preparation** (`src/credit_risk/data.py`)
   - UCI "Default of Credit Card Clients" dataset: 30,000 card holders, default in the following month.
   - Recodes undocumented category values, builds behavioural features (utilisation, 6-month average utilisation, payment ratio, maximum payment delay, months in arrears).
   - Leaves out `SEX` as a protected attribute.
2. **PD models** (`src/credit_risk/models.py`)
   - Logistic regression (logit) and a CART decision tree, each tuned with 5-fold stratified cross-validation on ROC-AUC.
   - The tree is limited in depth and leaf size so that it stays explainable.
3. **Model validation** (`src/credit_risk/validation.py`)
   - Discrimination: ROC-AUC with a bootstrap 95% confidence interval, Gini, Kolmogorov-Smirnov.
   - Calibration: Brier score, decile calibration table and plot, Hosmer-Lemeshow test.
   - Stability: Population Stability Index between development and test scores.
4. **Monte Carlo portfolio losses** (`src/credit_risk/montecarlo.py`)
   - One-factor Gaussian copula (Vasicek) with the Basel asset correlation for revolving retail (rho = 0.04).
   - EAD = drawn balance + 75% of the undrawn limit; LGD = 45%.
   - 20,000 scenarios: expected loss, VaR 99% and 99.9%, expected shortfall, unexpected loss.
   - Cross-check: the simulated 99.9% loss is compared with EL + Basel IRB capital (asymptotic single risk factor formula).

## Run it

```bash
pip install -r requirements.txt
# Download "default of credit card clients" from the UCI Machine Learning Repository (dataset 350)
# and save the .xls file in data/ (the Kaggle CSV "UCI_Credit_Card.csv" also works).
python run.py --data data/default_of_credit_card_clients.xls
pytest -q
```

Outputs go to `reports/`: `metrics.json`, `calibration.png` and `loss_distribution.png`.

`python run.py --synthetic` runs the whole pipeline on generated data. That is only a smoke test; its numbers mean nothing.

## Results

<!-- Fill in from reports/metrics.json after running on the real dataset. -->

| Model | Test AUC (95% CI) | Gini | KS | Brier | PSI |
|---|---|---|---|---|---|
| Logistic regression | | | | | |
| Decision tree | | | | | |

| Monte Carlo (test portfolio) | Value |
|---|---|
| Expected loss | |
| VaR 99.9% | |
| Expected shortfall 99.9% | |
| EL + IRB capital (analytical) | |

## Assumptions and limits

- LGD, CCF and asset correlation are fixed regulatory-style assumptions, not estimated from data.
- The dataset is one snapshot from 2005, so there is no out-of-time validation; the PSI here only compares two random samples.
- The Hosmer-Lemeshow test rejects small miscalibration on large samples, so it is read together with the calibration table.

## Tests

`tests/test_credit_risk.py` checks that the simulated expected loss matches the analytical one, that the simulated 99.9% loss of a large uniform portfolio is close to the IRB formula, and that the validation helpers behave as expected.
