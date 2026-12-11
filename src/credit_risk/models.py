"""Probability-of-default (PD) models: a logistic regression and a CART decision tree."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC

SEED = 42


def _preprocessor(scale: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
        ]
    )


def logistic_model() -> GridSearchCV:
    """Logit PD model with the regularisation strength chosen by 5-fold stratified CV on ROC-AUC."""
    pipe = Pipeline(
        [
            ("prep", _preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000)),
        ]
    )
    grid = {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1)


def tree_model() -> GridSearchCV:
    """CART decision tree; depth and leaf size limited so the tree stays explainable."""
    pipe = Pipeline(
        [
            ("prep", _preprocessor(scale=False)),
            ("clf", DecisionTreeClassifier(random_state=SEED)),
        ]
    )
    grid = {"clf__max_depth": [3, 4, 5, 6], "clf__min_samples_leaf": [100, 250, 500]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1)
