"""Part C: Segments, Spend Model and Revenue at Risk.

Reads `data/clean/subscribers.csv` (Part A) and `outputs/test_scores.csv` (Part B):
- Task 1: K-means clustering (K=2..8) on tenure, weekly hours watched, monthly recharge.
- Task 2: Segment profiles, Premium & At-Risk labels, manual new-subscriber assignment,
          writes `outputs/segments.csv` (2,400 rows).
- Task 3: Viewing collinearity (>0.9), Linear vs Ridge vs Lasso next-cycle recharge model,
          plus 5x 80% subsample stability test.
- Task 4: Ranks 480 test subscribers by revenue_at_risk = churn_prob * pred_next_recharge,
          writes top 15 to `outputs/retention_priority.csv`.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LassoCV, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUTS_DIR = ROOT / "outputs"

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CHOSEN_K = 4  # Chosen from {3, 4, 5} based on elbow, silhouette, and business interpretability


def run_clustering(subs: pd.DataFrame) -> pd.DataFrame:
    """Tasks 1 & 2: K-means sweep (2..8), segment profiling, and manual assignment."""
    X = subs[CLUSTER_COLS].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("=== K-MEANS SWEEP (K = 2 to 8) ===")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        print(f"K={k} | inertia={km.inertia_:8.1f} | silhouette={sil:.3f}")

    km_final = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
    subs = subs.copy()
    subs["cluster_id"] = km_final.fit_predict(X_scaled)

    profile = (
        subs.groupby("cluster_id")
        .agg(
            size=("subscriber_id", "count"),
            mean_tenure=("tenure_months", "mean"),
            mean_hours=("hours_watched_per_week", "mean"),
            mean_recharge=("monthly_recharge_inr", "mean"),
            churn_rate=("churned", "mean"),
        )
        .round(3)
    )

    premium_id = int(profile["mean_recharge"].idxmax())
    at_risk_id = int(profile["churn_rate"].idxmax())
    segment_names = {}
    for cid in profile.index:
        if cid == premium_id:
            segment_names[cid] = "Premium"
        elif cid == at_risk_id:
            segment_names[cid] = "At-Risk"
        else:
            segment_names[cid] = f"Core_Segment_{cid}"

    profile["segment_name"] = profile.index.map(segment_names)
    subs["segment_name"] = subs["cluster_id"].map(segment_names)
    print("\n=== SEGMENT PROFILES ===")
    print(profile.to_string())

    # Manual assignment of new subscriber: tenure=4, hours=15, recharge=520
    new_sub = np.array([[4.0, 15.0, 520.0]])
    new_sub_scaled = scaler.transform(pd.DataFrame(new_sub, columns=CLUSTER_COLS))
    dists = np.linalg.norm(km_final.cluster_centers_ - new_sub_scaled, axis=1)
    manual_cluster = int(np.argmin(dists))
    predict_cluster = int(km_final.predict(new_sub_scaled)[0])
    assert manual_cluster == predict_cluster, "Manual and predict() cluster mismatch!"
    print(
        f"\nNew subscriber (tenure=4, hours=15, INR 520) -> "
        f"manual cluster={manual_cluster} ({segment_names[manual_cluster]}), "
        f"predict()={predict_cluster} [MATCH]"
    )

    seg_out = subs[["subscriber_id", "cluster_id", "segment_name"]]
    seg_out.to_csv(OUTPUTS_DIR / "segments.csv", index=False)
    print(f"Wrote {len(seg_out)} rows to {OUTPUTS_DIR / 'segments.csv'}")
    return subs


def run_spend_model_and_rar(subs: pd.DataFrame, test_scores: pd.DataFrame) -> None:
    """Tasks 3 & 4: Collinearity, Linear/Ridge/Lasso, stability test, and Revenue at Risk."""
    # CHECK exact viewing column names against generate_data.py output
    viewing_cols = [
        c
        for c in subs.columns
        if any(k in c.lower() for k in ("hours", "hd", "sports", "channel"))
    ]
    print("\n=== VIEWING COLLINEARITY (PAIRS > 0.9) ===")
    corr = subs[viewing_cols].corr()
    for i, c1 in enumerate(viewing_cols):
        for c2 in viewing_cols[i + 1 :]:
            val = corr.loc[c1, c2]
            if abs(val) > 0.9:
                print(f"{c1} <-> {c2}: {val:.3f}")

    # Filter rows with non-null next_cycle_recharge_inr (~1,886 rows -> 1,508 train / 378 test)
    spend_df = subs.dropna(subset=["next_cycle_recharge_inr"]).copy()
    reg_features = [
        c
        for c in ["tenure_months", "monthly_recharge_inr"] + viewing_cols
        if c in spend_df.columns
    ]
    # Remove duplicates while preserving order
    reg_features = list(dict.fromkeys(reg_features))

    X = spend_df[reg_features]
    y = spend_df["next_cycle_recharge_inr"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"\nSpend model split: train={len(X_train)}, test={len(X_test)}")

    lin = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    ridge = Pipeline(
        [("scaler", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(-2, 3, 50)))]
    )
    lasso = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("reg", LassoCV(alphas=np.logspace(-2, 2, 50), cv=5, random_state=42)),
        ]
    )

    for name, pipe in [("Linear", lin), ("Ridge", ridge), ("Lasso", lasso)]:
        pipe.fit(X_train, y_train)
        r2 = r2_score(y_test, pipe.predict(X_test))
        extra = ""
        if hasattr(pipe.named_steps["reg"], "alpha_"):
            extra = f" | alpha={pipe.named_steps['reg'].alpha_:.4f}"
        print(f"{name:8s} | test_R2={r2:.4f}{extra}")

    lasso_coefs = pd.Series(lasso.named_steps["reg"].coef_, index=reg_features)
    zeroed = lasso_coefs[lasso_coefs.abs() < 1e-6].index.tolist()
    print(f"Lasso zeroed features: {zeroed}")

    # Task 3b: Stability test across five 80% subsamples (population std, ddof=0)
    best_alpha = float(ridge.named_steps["reg"].alpha_)
    hours_idx = reg_features.index("hours_watched_per_week")
    lin_coefs, ridge_coefs = [], []
    for seed in range(5):
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=0.80, random_state=seed
        )
        l_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        r_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=best_alpha))])
        l_pipe.fit(X_sub, y_sub)
        r_pipe.fit(X_sub, y_sub)
        lin_coefs.append(l_pipe.named_steps["reg"].coef_[hours_idx])
        ridge_coefs.append(r_pipe.named_steps["reg"].coef_[hours_idx])

    print(
        f"Stability test (ddof=0 population std of hours_watched_per_week coef) — "
        f"Linear: {np.std(lin_coefs, ddof=0):.3f} | Ridge: {np.std(ridge_coefs, ddof=0):.3f}"
    )

    # Task 4: Revenue at Risk for 480 test subscribers
    test_merged = test_scores.merge(subs, on="subscriber_id", how="left", suffixes=("", "_sub"))
    test_merged["pred_next_recharge_inr"] = np.round(
        ridge.predict(test_merged[reg_features]), 2
    )
    test_merged["revenue_at_risk_inr"] = np.round(
        test_merged["churn_prob"] * test_merged["pred_next_recharge_inr"], 2
    )

    top15 = (
        test_merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[
            [
                "subscriber_id",
                "segment_name",
                "churn_prob",
                "pred_next_recharge_inr",
                "revenue_at_risk_inr",
                "churned",
            ]
        ]
        .reset_index(drop=True)
    )
    top15.to_csv(OUTPUTS_DIR / "retention_priority.csv", index=False)
    print(
        f"\nWrote top 15 to {OUTPUTS_DIR / 'retention_priority.csv'} "
        f"(actual churned in top 15: {int(top15['churned'].sum())} / 15)"
    )
    print(top15.to_string(index=False))


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    subs = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    test_scores = pd.read_csv(OUTPUTS_DIR / "test_scores.csv")

    subs_with_segments = run_clustering(subs)
    run_spend_model_and_rar(subs_with_segments, test_scores)


if __name__ == "__main__":
    main()
