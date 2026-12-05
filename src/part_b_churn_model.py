"""Part B: Churn Prediction You Can Trust.

Builds leak-free recharge features as of 2026-03-31, performs stratified
train/val/test splitting (1440/480/480), demonstrates leakage, builds a
single leakage-free ColumnTransformer, compares baselines and tree depths,
tunes Logistic Regression and Random Forest with 5-fold StratifiedKFold,
selects cost-optimal threshold on validation, evaluates ONCE on test,
saves `outputs/churn_model.joblib`, and writes `outputs/test_scores.csv`.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUTS_DIR = ROOT / "outputs"

AS_OF_DATE = pd.Timestamp("2026-03-31")
COST_FN = 1200  # Missed churner
COST_FP = 300   # Needless retention offer
LEAKAGE_COLS = ["closure_request_logged", "next_cycle_recharge_inr"]
ID_AND_TARGET_COLS = ["subscriber_id", "churned"]


def build_features(
    subscribers_df: pd.DataFrame, recharges_df: pd.DataFrame
) -> pd.DataFrame:
    """Reusable feature builder (also imported by Part D Task 5).

    Adds n_success_6m, n_failed_6m, and recency_days as of 2026-03-31.
    Leaves recency_days as NaN when a subscriber has no successful recharge.
    """
    df = subscribers_df.copy()
    rec = recharges_df.copy()
    rec["recharge_date"] = pd.to_datetime(rec["recharge_date"])

    success_rec = rec[rec["status"] == "success"]
    failed_rec = rec[rec["status"] == "failed"]

    n_success = success_rec.groupby("subscriber_id").size().rename("n_success_6m")
    n_failed = failed_rec.groupby("subscriber_id").size().rename("n_failed_6m")
    last_success = (
        success_rec.groupby("subscriber_id")["recharge_date"]
        .max()
        .apply(lambda dt: (AS_OF_DATE - dt).days)
        .rename("recency_days")
    )

    df = df.merge(n_success, on="subscriber_id", how="left")
    df = df.merge(n_failed, on="subscriber_id", how="left")
    df = df.merge(last_success, on="subscriber_id", how="left")

    df["n_success_6m"] = df["n_success_6m"].fillna(0).astype(int)
    df["n_failed_6m"] = df["n_failed_6m"].fillna(0).astype(int)
    # Intentionally leave recency_days NaN for subscribers with no successful recharge
    return df


def make_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Single ColumnTransformer fitted on training rows only."""
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def compute_cost(y_true: np.ndarray, y_pred: np.ndarray) -> int:
    """Cost = 1,200 * FN + 300 * FP."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def tune_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, int]:
    """Sweep thresholds 0.10 to 0.90 (step 0.05) on validation set."""
    best_t, best_cost = 0.50, float("inf")
    for t in np.round(np.arange(0.10, 0.91, 0.05), 2):
        preds = (val_probs >= t).astype(int)
        cost = compute_cost(y_val, preds)
        if cost < best_cost:
            best_cost = cost
            best_t = float(t)
    return best_t, int(best_cost)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

    df = build_features(subs, recharges)
    print(f"Missing recency_days count: {df['recency_days'].isna().sum()}")

    # Stratified split: 20% test, then 25% of remaining = validation (1440/480/480)
    train_val_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df["churned"], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.25, stratify=train_val_df["churned"], random_state=42
    )
    print(
        f"Split sizes — Train: {len(train_df)} (churn={train_df['churned'].sum()}), "
        f"Val: {len(val_df)} (churn={val_df['churned'].sum()}), "
        f"Test: {len(test_df)} (churn={test_df['churned'].sum()})"
    )

    y_train = train_df["churned"].values
    y_val = val_df["churned"].values
    y_test = test_df["churned"].values

    # Task 2b: Leakage experiment (with vs without leakage columns)
    print("\n=== LEAKAGE EXPERIMENT ===")
    for label, drop_cols in [
        ("WITH leakage", ID_AND_TARGET_COLS),
        ("WITHOUT leakage", ID_AND_TARGET_COLS + LEAKAGE_COLS),
    ]:
        X_tr = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
        X_va = val_df.drop(columns=[c for c in drop_cols if c in val_df.columns])
        pipe = Pipeline(
            [
                ("prep", make_preprocessor(X_tr)),
                ("clf", RandomForestClassifier(random_state=42)),
            ]
        )
        pipe.fit(X_tr, y_train)
        preds = pipe.predict(X_va)
        print(
            f"{label}: val_acc={accuracy_score(y_val, preds):.3f}, "
            f"val_f1={f1_score(y_val, preds):.3f}"
        )

    # Leak-free feature matrices
    drop_all = [c for c in ID_AND_TARGET_COLS + LEAKAGE_COLS if c in df.columns]
    X_train = train_df.drop(columns=drop_all)
    X_val = val_df.drop(columns=drop_all)
    X_test = test_df.drop(columns=drop_all)

    # Task 3: Preprocessing check (fit on training rows only)
    prep = make_preprocessor(X_train)
    X_train_t = prep.fit_transform(X_train)
    feature_names = prep.get_feature_names_out()
    age_idx = list(X_train.select_dtypes(include=[np.number]).columns).index("age")
    median_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    print(f"\nPreprocessor output columns: {X_train_t.shape[1]} | Train median age: {median_age:.1f}")

    # Task 4: Baselines and Decision Tree depth sweep (1..10)
    print("\n=== BASELINES ===")
    for name, clf in [
        ("Majority", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)),
        ("DecisionTree (unrestricted)", DecisionTreeClassifier(random_state=42)),
        ("RandomForest (default)", RandomForestClassifier(random_state=42)),
    ]:
        pipe = Pipeline([("prep", make_preprocessor(X_train)), ("clf", clf)])
        pipe.fit(X_train, y_train)
        p_val = pipe.predict(X_val)
        print(
            f"{name:30s} | val_acc={accuracy_score(y_val, p_val):.3f} | "
            f"val_f1={f1_score(y_val, p_val):.3f}"
        )

    print("\n=== DECISION TREE DEPTH SWEEP (1 to 10) ===")
    for depth in range(1, 11):
        pipe = Pipeline(
            [
                ("prep", make_preprocessor(X_train)),
                ("clf", DecisionTreeClassifier(max_depth=depth, random_state=42)),
            ]
        )
        pipe.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, pipe.predict(X_train))
        va_f1 = f1_score(y_val, pipe.predict(X_val))
        print(f"depth={depth:2d} | train_acc={tr_acc:.3f} | val_f1={va_f1:.3f}")

    # Task 5: 5-Fold StratifiedKFold GridSearch on training rows only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", make_preprocessor(X_train)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_std = lr_grid.cv_results_["std_test_score"][lr_grid.best_index_]
    print(
        f"\nCV Best LogisticRegression: {lr_grid.best_params_} | "
        f"mean_f1={lr_grid.best_score_:.3f} (std={lr_std:.3f})"
    )

    # 45 combinations (5 x 3 x 3 = 45, 225 fits) — CHECK grid values against full portal spec
    rf_grid = GridSearchCV(
        Pipeline(
            [
                ("prep", make_preprocessor(X_train)),
                ("clf", RandomForestClassifier(random_state=42)),
            ]
        ),
        param_grid={
            "clf__max_depth": [4, 6, 8, 10, None],
            "clf__max_features": [3, 5, "sqrt"],
            "clf__n_estimators": [50, 100, 200],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_std = rf_grid.cv_results_["std_test_score"][rf_grid.best_index_]
    print(
        f"CV Best RandomForest: {rf_grid.best_params_} | "
        f"mean_f1={rf_grid.best_score_:.3f} (std={rf_std:.3f})"
    )

    # Task 6: Threshold by cost on validation set
    lr_val_probs = lr_grid.best_estimator_.predict_proba(X_val)[:, 1]
    rf_val_probs = rf_grid.best_estimator_.predict_proba(X_val)[:, 1]

    lr_t, lr_val_cost = tune_threshold(y_val, lr_val_probs)
    rf_t, rf_val_cost = tune_threshold(y_val, rf_val_probs)
    print(f"\nValidation Cost — LR: INR {lr_val_cost:,} (t={lr_t}) | RF: INR {rf_val_cost:,} (t={rf_t})")

    # Select winning model strictly by validation cost
    if lr_val_cost <= rf_val_cost:
        best_name, best_model, best_t = "LogisticRegression", lr_grid.best_estimator_, lr_t
    else:
        best_name, best_model, best_t = "RandomForest", rf_grid.best_estimator_, rf_t

    # Task 6b: Evaluate ONCE on test set
    no_action_cost = int(COST_FN * y_test.sum())
    offer_all_cost = int(COST_FP * (y_test == 0).sum())
    print(f"\n=== TEST SET EVALUATION (USED ONCE) ===")
    print(f"Baselines — No action: INR {no_action_cost:,} | Offer everybody: INR {offer_all_cost:,}")

    for name, model, t in [
        ("RandomForest", rf_grid.best_estimator_, rf_t),
        ("LogisticRegression", lr_grid.best_estimator_, lr_t),
    ]:
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= t).astype(int)
        print(
            f"{name:20s} | t={t:.2f} | recall={recall_score(y_test, preds):.3f} | "
            f"f1={f1_score(y_test, preds):.3f} | cost=INR {compute_cost(y_test, preds):,}"
        )

    # Task 7: Explainability (top 5 RF features + LR coefficient signs)
    rf_names = rf_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    rf_imp = pd.Series(
        rf_grid.best_estimator_.named_steps["clf"].feature_importances_, index=rf_names
    ).sort_values(ascending=False)
    print("\nTop 5 RandomForest features:")
    print(rf_imp.head(5).round(4).to_string())

    lr_names = lr_grid.best_estimator_.named_steps["prep"].get_feature_names_out()
    lr_coefs = pd.Series(
        lr_grid.best_estimator_.named_steps["clf"].coef_[0], index=lr_names
    ).sort_values(key=abs, ascending=False)
    print("\nTop 5 LogisticRegression coefficients (by magnitude):")
    print(lr_coefs.head(5).round(4).to_string())

    # Save model, reload, and verify identical predictions
    model_path = OUTPUTS_DIR / "churn_model.joblib"
    joblib.dump({"model": best_model, "threshold": best_t, "model_name": best_name}, model_path)
    reloaded = joblib.load(model_path)
    test_probs = best_model.predict_proba(X_test)[:, 1]
    reloaded_probs = reloaded["model"].predict_proba(X_test)[:, 1]
    assert np.allclose(test_probs, reloaded_probs), "Reloaded model predictions mismatch!"
    print(f"\nSaved {best_name} to {model_path} and verified reload consistency.")

    # Write outputs/test_scores.csv (480 rows)
    scores_df = pd.DataFrame(
        {
            "subscriber_id": test_df["subscriber_id"].values,
            "churned": y_test,
            "churn_prob": np.round(test_probs, 6),
            "churn_pred": (test_probs >= best_t).astype(int),
        }
    )
    scores_df.to_csv(OUTPUTS_DIR / "test_scores.csv", index=False)
    print(f"Wrote {len(scores_df)} rows to {OUTPUTS_DIR / 'test_scores.csv'}")


if __name__ == "__main__":
    main()
