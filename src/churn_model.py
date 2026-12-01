
"""Training and inference utilities for the churn risk project."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


TARGET = "churn"

NUMERIC = [
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "late_payments_12m",
    "usage_change_pct",
]

CATEGORICAL = [
    "contract",
    "internet_service",
    "payment_method",
    "autopay",
]

FEATURES = NUMERIC + CATEGORICAL


def make_demo_data(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Create a clearly labeled synthetic dataset for a zero-setup demo."""

    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 73, n)
    monthly = np.clip(rng.normal(72, 24, n), 18, 150)
    tickets = rng.poisson(1.1, n)
    late = rng.binomial(3, 0.17, n)
    usage = np.clip(rng.normal(-2, 22, n), -80, 100)

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        n,
        p=[0.55, 0.28, 0.17],
    )

    internet = rng.choice(
        ["Fiber", "DSL", "None"],
        n,
        p=[0.52, 0.38, 0.10],
    )

    payment = rng.choice(
        ["Electronic check", "Credit card", "Bank transfer", "Mailed check"],
        n,
    )

    autopay = rng.choice(
        ["Yes", "No"],
        n,
        p=[0.58, 0.42],
    )

    logit = (
        -2.0
        - 0.035 * tenure
        + 0.018 * (monthly - 70)
        + 0.38 * tickets
        + 0.42 * late
        - 0.018 * usage
        + 0.9 * (contract == "Month-to-month")
        - 0.55 * (contract == "Two year")
        + 0.45 * (payment == "Electronic check")
        - 0.55 * (autopay == "Yes")
    )

    probability = 1 / (1 + np.exp(-logit))

    return pd.DataFrame({
        "tenure_months": tenure,
        "monthly_charges": monthly.round(2),
        "support_tickets_90d": tickets,
        "late_payments_12m": late,
        "usage_change_pct": usage.round(1),
        "contract": contract,
        "internet_service": internet,
        "payment_method": payment,
        "autopay": autopay,
        TARGET: rng.binomial(1, probability),
    })


def build_pipeline(estimator=None) -> Pipeline:
    """Build preprocessing and machine-learning pipeline."""

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])

    # FIX: Do not use 'estimator or ...' here.
    # RandomForestClassifier has a __len__ method that causes an error
    # before fitting when Python evaluates its truth value.
    if estimator is None:
        estimator = LogisticRegression(
            class_weight="balanced",
            max_iter=1500,
            random_state=42,
        )

    return Pipeline([
        ("prep", prep),
        ("model", estimator),
    ])


def train(
    data: pd.DataFrame,
    output: str | Path = "artifacts",
    data_note: str = "User-provided dataset",
) -> dict:
    """Split, train, select an F1 operating threshold, evaluate, and persist."""

    missing = set(FEATURES + [TARGET]) - set(data.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing columns: {sorted(missing)}"
        )

    clean = data[FEATURES + [TARGET]].copy()

    clean[TARGET] = clean[TARGET].replace({
        "Yes": 1,
        "No": 0,
        "yes": 1,
        "no": 0,
    }).astype(int)

    train_df, test_df = train_test_split(
        clean,
        test_size=0.2,
        random_state=42,
        stratify=clean[TARGET],
    )

    fit_df, val_df = train_test_split(
        train_df,
        test_size=0.25,
        random_state=42,
        stratify=train_df[TARGET],
    )

    # Two models will be trained and compared.
    candidates = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1500,
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    }

    validation = {}
    fitted = {}

    for name, estimator in candidates.items():

        print(f"\nTraining {name}...")

        candidate = build_pipeline(estimator).fit(
            fit_df[FEATURES],
            fit_df[TARGET],
        )

        probabilities = candidate.predict_proba(
            val_df[FEATURES]
        )[:, 1]

        validation[name] = float(
            average_precision_score(
                val_df[TARGET],
                probabilities,
            )
        )

        fitted[name] = candidate

        print(
            f"{name} Validation PR-AUC: "
            f"{validation[name]:.4f}"
        )

    # Select the model with the highest validation PR-AUC.
    model_name = max(validation, key=validation.get)
    model = fitted[model_name]

    print(f"\nSelected Model: {model_name}")

    # Find the best classification threshold using validation data.
    val_prob = model.predict_proba(
        val_df[FEATURES]
    )[:, 1]

    thresholds = np.linspace(0.10, 0.90, 81)

    best_threshold = float(
        max(
            thresholds,
            key=lambda t: f1_score(
                val_df[TARGET],
                val_prob >= t,
                zero_division=0,
            ),
        )
    )

    # Evaluate on the held-out test set.
    test_prob = model.predict_proba(
        test_df[FEATURES]
    )[:, 1]

    pred = test_prob >= best_threshold

    tn, fp, fn, tp = confusion_matrix(
        test_df[TARGET],
        pred,
        labels=[0, 1],
    ).ravel()

    metrics = {
        "roc_auc": float(
            roc_auc_score(test_df[TARGET], test_prob)
        ),

        "pr_auc": float(
            average_precision_score(test_df[TARGET], test_prob)
        ),

        "precision": float(
            precision_score(
                test_df[TARGET],
                pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                test_df[TARGET],
                pred,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                test_df[TARGET],
                pred,
                zero_division=0,
            )
        ),

        "brier_score": float(
            brier_score_loss(test_df[TARGET], test_prob)
        ),

        "threshold": best_threshold,
        "selected_model": model_name,
        "validation_pr_auc_by_model": validation,

        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },

        "test_rows": int(len(test_df)),
        "churn_rate_test": float(test_df[TARGET].mean()),
        "data_note": data_note,
    }

    # Save the trained model and evaluation metrics.
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "threshold": best_threshold,
            "features": FEATURES,
        },
        out / "churn_model.joblib",
    )

    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nModel saved successfully!")
    print(f"Output directory: {out.resolve()}")

    return metrics


def predict(
    model_bundle: dict,
    customers: pd.DataFrame,
) -> pd.DataFrame:
    """Predict churn probability and risk category for customers."""

    probs = model_bundle["model"].predict_proba(
        customers[FEATURES]
    )[:, 1]

    threshold = model_bundle["threshold"]

    return pd.DataFrame({
        "churn_probability": probs,

        "risk_band": pd.cut(
            probs,
            [-1, 0.30, 0.60, 1],
            labels=["Low", "Medium", "High"],
        ).astype(str),

        "prioritize_retention": probs >= threshold,
    }, index=customers.index)
