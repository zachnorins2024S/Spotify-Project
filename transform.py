"""
transforms and checks (fit on training split only).

Merges preprocess.py, normality_tests.py, and pca.py. Runs after split_and_groups.py
and before models.py. Every scaler, log decision, encoder, and PCA is fit on the
training split. The test split is only transformed.

Steps
1. Fill missing feature values with the training median
2. Choose log1p features from training skewness (skew > 1 and minimum >= 0)
3. Standardize the continuous features with a scaler fit on training data
4. One hot encode explicit, key, mode, and time_signature with an encoder fit on training data
5. Run Shapiro-Wilk, D'Agostino K2, and Anderson-Darling before and after the transform
6. Fit PCA on the standardized continuous features, keeping enough components for 80% variance

Outputs
processed/model_input/   X and y files for train and test, transformed values, fitted transformers
processed/analysis/      normality tests, Q-Q points, PCA scree and projections
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SPLIT_DIR = Path("processed/split")
MODEL_DIR = Path("processed/model_input")
ANALYSIS_DIR = Path("processed/analysis")
RANDOM_STATE = 42
SKEW_THRESHOLD = 1.0
PCA_VARIANCE = 0.80
ALPHA = 0.05
SW_MAX_N = 5000
QQ_MAX_POINTS = 1000

CONTINUOUS = [
    "duration_min", "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]
CATEGORICAL = ["explicit", "key", "mode", "time_signature"]
TARGET = "pop_class"
META_COLS = ["track_id", "track_name", "artists", "genre_group", "popularity", TARGET]
HOVER_COLS = ["track_id", "track_name", "genre_group", "popularity", TARGET]


def load_split():
    train = pd.read_csv(SPLIT_DIR / "train_tracks.csv")
    test = pd.read_csv(SPLIT_DIR / "test_tracks.csv")
    for frame in (train, test):
        if "duration_min" not in frame.columns:
            frame["duration_min"] = frame["duration_ms"] / 60_000
        frame["explicit"] = frame["explicit"].astype(str).str.lower() \
            .map({"true": 1, "false": 0}).fillna(0).astype(int)
    return train, test


def choose_log_features(train):
    #Pick log1p features from training data only.
    chosen, report = [], {}
    for col in CONTINUOUS:
        values = train[col].dropna()
        skew = float(values.skew())
        nonneg = bool(values.min() >= 0)
        apply = nonneg and skew > SKEW_THRESHOLD
        report[col] = {"train_skew": round(skew, 4), "train_min": float(values.min()),
                       "log1p_applied": apply}
        if apply:
            chosen.append(col)
    return chosen, report


def apply_log(frame, cols):
    out = frame.copy()
    for col in cols:
        out[col] = np.log1p(out[col].clip(lower=0))
    return out


def build_features(train, test):
    #Fill, log, scale, and encode. Every fitted value comes from the training split.
    fill_values = train[CONTINUOUS].median()
    train[CONTINUOUS] = train[CONTINUOUS].fillna(fill_values)
    test[CONTINUOUS] = test[CONTINUOUS].fillna(fill_values)
    before = train[CONTINUOUS].copy()

    log_cols, log_report = choose_log_features(train)
    train_t = apply_log(train, log_cols)
    test_t = apply_log(test, log_cols)

    scaler = StandardScaler()
    train_t[CONTINUOUS] = scaler.fit_transform(train_t[CONTINUOUS])
    test_t[CONTINUOUS] = scaler.transform(test_t[CONTINUOUS])

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=int)
    train_cat = encoder.fit_transform(train[CATEGORICAL].astype(str))
    test_cat = encoder.transform(test[CATEGORICAL].astype(str))
    cat_names = list(encoder.get_feature_names_out(CATEGORICAL))

    X_train = pd.concat([train_t[CONTINUOUS].reset_index(drop=True),
                         pd.DataFrame(train_cat, columns=cat_names)], axis=1)
    X_test = pd.concat([test_t[CONTINUOUS].reset_index(drop=True),
                        pd.DataFrame(test_cat, columns=cat_names)], axis=1)
    after = train_t[CONTINUOUS].copy()

    artifacts = {"scaler": scaler, "encoder": encoder, "log_cols": log_cols,
                 "fill_values": fill_values.to_dict(), "continuous": CONTINUOUS,
                 "categorical": CATEGORICAL}
    return X_train, X_test, before, after, log_cols, log_report, fill_values, artifacts


def run_tests(values, feature, stage, rng):
    x = values.dropna().to_numpy(dtype=float)
    rows = []

    sw_sample = x if len(x) <= SW_MAX_N else rng.choice(x, SW_MAX_N, replace=False)
    sw_stat, sw_p = stats.shapiro(sw_sample)
    rows.append({"feature": feature, "stage": stage, "method": "Shapiro-Wilk",
                 "statistic": sw_stat, "p_value": sw_p,
                 "decision": "reject normality" if sw_p < ALPHA else "fail to reject",
                 "n_used": len(sw_sample), "critical_value_5pct": np.nan})

    k2_stat, k2_p = stats.normaltest(x)
    rows.append({"feature": feature, "stage": stage, "method": "D'Agostino K2",
                 "statistic": k2_stat, "p_value": k2_p,
                 "decision": "reject normality" if k2_p < ALPHA else "fail to reject",
                 "n_used": len(x), "critical_value_5pct": np.nan})

    # Anderson-Darling reports critical values, not p-values, so the decision uses the 5% value
    ad = stats.anderson(x, dist="norm")
    crit_5 = float(ad.critical_values[list(ad.significance_level).index(5.0)])
    rows.append({"feature": feature, "stage": stage, "method": "Anderson-Darling",
                 "statistic": ad.statistic, "p_value": np.nan,
                 "decision": "reject normality" if ad.statistic > crit_5 else "fail to reject",
                 "n_used": len(x), "critical_value_5pct": crit_5})
    return rows


def qq_points(values, feature, stage, rng):
    x = values.dropna().to_numpy(dtype=float)
    (theo, obs), _ = stats.probplot(x, dist="norm")
    if len(theo) > QQ_MAX_POINTS:
        idx = np.sort(rng.choice(len(theo), QQ_MAX_POINTS, replace=False))
        theo, obs = theo[idx], obs[idx]
    return pd.DataFrame({"feature": feature, "stage": stage,
                         "theoretical_quantile": theo, "observed_quantile": obs})


def run_normality(before, after, rng):
    # Normality tests and Q-Q points, before and after the transform, training data only.
    test_rows, qq_frames = [], []
    for stage, frame in (("before", before), ("after", after)):
        for feature in frame.columns:
            test_rows += run_tests(frame[feature], feature, stage, rng)
            qq_frames.append(qq_points(frame[feature], feature, stage, rng))

    tests = pd.DataFrame(test_rows)
    tests["statistic"] = tests["statistic"].round(6)
    tests["p_value"] = tests["p_value"].apply(lambda p: "" if pd.isna(p) else f"{p:.3e}")
    return tests, pd.concat(qq_frames, ignore_index=True)


def run_pca(X_train, X_test, y_train, y_test):
    # PCA on standardized continuous features. The component count comes from training data.
    full = PCA(random_state=RANDOM_STATE).fit(X_train[CONTINUOUS])
    cumulative = full.explained_variance_ratio_.cumsum()
    n_keep = max(int((cumulative < PCA_VARIANCE).sum() + 1), 2)

    pca = PCA(n_components=n_keep, random_state=RANDOM_STATE).fit(X_train[CONTINUOUS])
    train_scores = pca.transform(X_train[CONTINUOUS])
    test_scores = pca.transform(X_test[CONTINUOUS])

    scree = pd.DataFrame({
        "component": [f"component_{i + 1}" for i in range(len(full.explained_variance_ratio_))],
        "explained_variance_ratio": full.explained_variance_ratio_.round(6),
        "cumulative_ratio": cumulative.round(6),
        "kept": [i < n_keep for i in range(len(full.explained_variance_ratio_))],
    })

    score_cols = [f"component_{i + 1}" for i in range(n_keep)]
    train_out = pd.concat([
        pd.DataFrame(train_scores[:, :2], columns=["component_1", "component_2"]),
        y_train[HOVER_COLS],
    ], axis=1)
    test_out = pd.concat([
        pd.DataFrame(test_scores, columns=score_cols),
        y_test[HOVER_COLS],
    ], axis=1)

    return pca, n_keep, scree, train_out, test_out


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RANDOM_STATE)

    train, test = load_split()
    (X_train, X_test, before, after, log_cols, log_report,
     fill_values, artifacts) = build_features(train, test)

    y_train = train[META_COLS].reset_index(drop=True)
    y_test = test[META_COLS].reset_index(drop=True)

    # Checks
    assert list(X_train.columns) == list(X_test.columns), "Train and test columns differ"
    assert not X_train.isna().any().any(), "NaN left in X_train"
    assert not X_test.isna().any().any(), "NaN left in X_test"
    assert "popularity" not in X_train.columns, "popularity leaked into features"
    means = X_train[CONTINUOUS].mean().round(6)
    stds = X_train[CONTINUOUS].std(ddof=0).round(6)
    assert (means.abs() < 1e-6).all() and ((stds - 1).abs() < 1e-6).all(), \
        "Training standardization is off"

    # Model input files (read by models.py)
    X_train.to_csv(MODEL_DIR / "X_train.csv", index=False)
    X_test.to_csv(MODEL_DIR / "X_test.csv", index=False)
    y_train.to_csv(MODEL_DIR / "y_train.csv", index=False)
    y_test.to_csv(MODEL_DIR / "y_test.csv", index=False)
    before.to_csv(MODEL_DIR / "continuous_before_transform_train.csv", index=False)
    after.to_csv(MODEL_DIR / "continuous_after_transform_train.csv", index=False)
    joblib.dump(artifacts, MODEL_DIR / "fitted_transforms.joblib")

    summary = {
        "random_state": RANDOM_STATE,
        "fit_on": "training split only",
        "target": TARGET,
        "feature_columns": list(X_train.columns),
        "n_features": int(X_train.shape[1]),
        "continuous_features": CONTINUOUS,
        "log1p_features": log_cols,
        "log_decision_report": log_report,
        "categorical_features_one_hot": CATEGORICAL,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fill_values_from_train_median": fill_values.round(6).to_dict(),
        "train_means_after": means.to_dict(),
        "train_stds_after": stds.to_dict(),
        "excluded_from_features": ["popularity", "track_id", "track_name", "artists",
                                   "album_name", "track_genre", "genre_group", "pop_class",
                                   "flag_* columns", "iqr_flag_* columns"],
    }
    with open(MODEL_DIR / "preprocess_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Normality tests
    tests, qq = run_normality(before, after, rng)
    tests.to_csv(ANALYSIS_DIR / "normality_tests.csv", index=False)
    qq.to_csv(ANALYSIS_DIR / "normality_qq_points.csv", index=False)

    # PCA
    pca, n_keep, scree, pca_train, pca_test = run_pca(X_train, X_test, y_train, y_test)
    scree.to_csv(ANALYSIS_DIR / "pca_variance.csv", index=False)
    pca_train.to_csv(ANALYSIS_DIR / "pca_projection.csv", index=False)
    pca_test.to_csv(ANALYSIS_DIR / "pca_test_scores.csv", index=False)
    joblib.dump({"pca": pca, "continuous": CONTINUOUS, "n_components": n_keep},
                MODEL_DIR / "fitted_pca.joblib")

    print(f"Train / test rows:        {len(X_train):,} / {len(X_test):,}")
    print(f"Feature count:            {X_train.shape[1]}")
    print(f"Log1p applied to:         {log_cols}")
    print(f"Normality rejections:     {(tests['decision'] == 'reject normality').sum()} of {len(tests)}")
    print(f"PCA components kept:      {n_keep}  ({pca.explained_variance_ratio_.sum():.2f} of variance)")
    print(f"Outputs in:               {MODEL_DIR}/ and {ANALYSIS_DIR}/")


if __name__ == "__main__":
    main()