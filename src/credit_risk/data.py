"""Load and prepare the UCI "Default of Credit Card Clients" dataset (30,000 Taiwanese card holders, 2005).

Source: Yeh, I-C. (2009). UCI Machine Learning Repository, dataset 350.
The file comes as .xls (header on the second row) or as the Kaggle CSV "UCI_Credit_Card.csv".
Both layouts are accepted.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "default"
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]

# SEX is deliberately left out of the model: it is a protected attribute.
CATEGORICAL = ["EDUCATION", "MARRIAGE"]


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the .xls or .csv file and return it with a binary column named ``default``."""
    path = Path(path)
    if path.suffix.lower() in {".xls", ".xlsx"}:
        df = pd.read_excel(path, header=1)
    else:
        df = pd.read_csv(path)

    target_names = ["default payment next month", "default.payment.next.month", TARGET]
    found = [c for c in target_names if c in df.columns]
    if not found:
        raise ValueError(f"No target column found; expected one of {target_names}")
    df = df.rename(columns={found[0]: TARGET})
    if "PAY_1" in df.columns and "PAY_0" not in df.columns:
        df = df.rename(columns={"PAY_1": "PAY_0"})
    return df.drop(columns=[c for c in ["ID"] if c in df.columns])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix undocumented category codes, as described in the dataset's documentation."""
    df = df.copy()
    # EDUCATION: 1 graduate school, 2 university, 3 high school, 4 others; 0, 5 and 6 are undocumented.
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)
    # MARRIAGE: 1 married, 2 single, 3 others; 0 is undocumented.
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add behavioural features a credit analyst would expect to see."""
    df = df.copy()
    limit = df["LIMIT_BAL"].clip(lower=1)
    df["utilisation"] = (df["BILL_AMT1"].clip(lower=0) / limit).clip(upper=3)
    df["avg_utilisation_6m"] = (df[BILL].clip(lower=0).mean(axis=1) / limit).clip(upper=3)
    bill = df["BILL_AMT1"].clip(lower=1)
    df["payment_ratio"] = (df["PAY_AMT1"] / bill).clip(upper=2)
    df["max_delay"] = df[PAY_STATUS].max(axis=1).clip(lower=0)
    df["months_delayed"] = (df[PAY_STATUS] > 0).sum(axis=1)
    df["log_limit"] = np.log1p(df["LIMIT_BAL"])
    return df


NUMERIC = [
    "log_limit",
    "AGE",
    "utilisation",
    "avg_utilisation_6m",
    "payment_ratio",
    "max_delay",
    "months_delayed",
    "PAY_0",
    "PAY_2",
]


def make_synthetic(n: int = 30_000, seed: int = 0) -> pd.DataFrame:
    """Generate data with the same columns as the UCI file.

    Only for tests and for a quick demo without the real file. Results on synthetic data
    say nothing about real credit risk and must not be reported.
    """
    rng = np.random.default_rng(seed)
    limit = rng.choice([10_000, 30_000, 50_000, 100_000, 200_000, 300_000, 500_000], size=n)
    age = rng.integers(21, 70, size=n)
    risk = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "LIMIT_BAL": limit,
            "SEX": rng.integers(1, 3, size=n),
            "EDUCATION": rng.choice([0, 1, 2, 3, 4, 5, 6], size=n, p=[0.01, 0.35, 0.46, 0.16, 0.01, 0.005, 0.005]),
            "MARRIAGE": rng.choice([0, 1, 2, 3], size=n, p=[0.01, 0.45, 0.53, 0.01]),
            "AGE": age,
        }
    )
    for i, col in enumerate(PAY_STATUS):
        delay = np.round(risk * 1.2 + rng.normal(scale=0.8, size=n) - 0.5 + 0.1 * i)
        df[col] = np.clip(delay, -2, 8).astype(int)
    for i, col in enumerate(BILL):
        df[col] = np.maximum(0, limit * np.clip(0.4 + 0.2 * risk + rng.normal(scale=0.2, size=n), 0, 1.2)).round()
    for i, col in enumerate(PAY_AMT):
        df[col] = np.maximum(0, df[BILL[i]] * np.clip(0.2 - 0.08 * risk + rng.normal(scale=0.1, size=n), 0, 1)).round()
    logit = -1.6 + 0.9 * risk + 0.4 * (df["PAY_0"] > 0) - 0.15 * np.log(limit / 50_000)
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model features and the target."""
    df = add_features(clean(df))
    return df[NUMERIC + CATEGORICAL], df[TARGET]
