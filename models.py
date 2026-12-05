"""
modeling and tests.

Runs after transform.py. Reads the training and test files it wrote and
does no scaling, encoding, or splitting itself

Steps
1. Hypothesis tests on raw training values. This includes Welch t-test, variance F-test, one-way ANOVA.
2. Similarity, so covariance and correlation of the continuous features, Euclidean
   distances between genre group centroids, and Mahalanobis distance per track.
3. Regression and regularization: OLS, Ridge (L2), Lasso (L1), ElasticNet,
   with VIF and the SVD condition number.
4. Classification of high vs low popularity. This is KNN, decision tree, Naive Bayes,
   LDA, random forest. Stratified 5-fold CV on training data, one test evaluation.
5. Clustering: k-means (k by silhouette) and GMM/EM (k by BIC), compared with
   genre group using the adjusted Rand index.
6. LDA projection of genre groups for the front end plot.
7. Isolation Forest flags, reported by genre group. Flagged, not removed.

Outputs go to processed/analysis/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score, mean_squared_error, r2_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

SPLIT_DIR = Path("processed/split")
MODEL_DIR = Path("processed/model_input")
OUT_DIR = Path("processed/analysis")
ALPHA = 0.05
RANDOM_STATE = 42
ALPHAS = np.logspace(-3, 3, 25)
N_SILHOUETTE_SAMPLE = 10_000
K_RANGE = range(2, 9)
HOVER_COLS = ["track_id", "track_name", "genre_group", "popularity", "pop_class"]

CONTINUOUS = json.loads((MODEL_DIR / "preprocess_summary.json").read_text())["continuous_features"]


def decide(p):
    return "reject H0" if p < ALPHA else "fail to reject H0"


def load():
    X_train = pd.read_csv(MODEL_DIR / "X_train.csv")
    X_test = pd.read_csv(MODEL_DIR / "X_test.csv")
    y_train = pd.read_csv(MODEL_DIR / "y_train.csv")
    y_test = pd.read_csv(MODEL_DIR / "y_test.csv")
    raw_train = pd.read_csv(SPLIT_DIR / "train_tracks.csv")
    return X_train, X_test, y_train, y_test, raw_train


def hypothesis_tests(raw_train):
    # Three tests on raw training values. Each row states H0, H1, and the decision.
    rows = []
    exp = raw_train.loc[raw_train["explicit"] == True, "popularity"]
    non = raw_train.loc[raw_train["explicit"] == False, "popularity"]

    t, p = stats.ttest_ind(exp, non, equal_var=False)
    rows.append({
        "test": "Welch t-test",
        "question": "Mean popularity, explicit vs non-explicit",
        "H0": "Mean popularity is equal in both groups",
        "H1": "Mean popularity differs between the groups",
        "statistic": round(t, 2), "p_value": f"{p:.3e}",
        "decision_alpha_0.05": decide(p),
    })

    F = np.var(exp, ddof=1) / np.var(non, ddof=1)
    dfn, dfd = len(exp) - 1, len(non) - 1
    p_f = 2 * min(stats.f.cdf(F, dfn, dfd), stats.f.sf(F, dfn, dfd))
    rows.append({
        "test": "F-test (variance ratio)",
        "question": "Popularity variance, explicit vs non-explicit",
        "H0": "Popularity variances are equal in both groups",
        "H1": "Popularity variances differ",
        "statistic": round(F, 2), "p_value": f"{p_f:.3e}",
        "decision_alpha_0.05": decide(p_f),
    })

    groups = [g["energy"].values for _, g in raw_train.groupby("genre_group")]
    F2, p2 = stats.f_oneway(*groups)
    rows.append({
        "test": "One-way ANOVA F-test",
        "question": "Mean energy across genre groups",
        "H0": "Mean energy is equal across all genre groups",
        "H1": "At least one genre group has a different mean energy",
        "statistic": round(F2, 2), "p_value": f"{p2:.3e}",
        "decision_alpha_0.05": decide(p2),
    })
    return pd.DataFrame(rows)


def similarity(X_train, y_train):
    #Covariance, correlation, centroid distances, and Mahalanobis distance per track.
    cont = X_train[CONTINUOUS]

    cont.cov().round(2).rename_axis("feature").to_csv(OUT_DIR / "covariance_matrix.csv")
    corr = cont.corr()
    corr.round(2).rename_axis("feature").to_csv(OUT_DIR / "correlation_matrix.csv")

    centroids = cont.groupby(y_train["genre_group"].values).mean()
    dist = squareform(pdist(centroids.values, metric="euclidean"))
    pd.DataFrame(dist, index=centroids.index, columns=centroids.index).round(2) \
        .rename_axis("genre_group").to_csv(OUT_DIR / "group_distances.csv")

    S_inv = np.linalg.pinv(np.cov(cont.values, rowvar=False))
    diff = cont.values - cont.values.mean(axis=0)
    maha = np.sqrt(np.einsum("ij,jk,ik->i", diff, S_inv, diff))
    pd.DataFrame({"track_id": y_train["track_id"], "mahalanobis": np.round(maha, 2)}) \
        .to_csv(OUT_DIR / "mahalanobis_distances.csv", index=False)
    return corr


def regression(X_train, X_test, y_train, y_test):
    # Regression on popularity. VIF and condition number use the continuous features.
    yt, ye = y_train["popularity"].values, y_test["popularity"].values

    # Diagonal of the inverse correlation matrix equals VIF for standardized variables
    corr = np.corrcoef(X_train[CONTINUOUS].values, rowvar=False)
    vif = pd.DataFrame({"feature": CONTINUOUS,
                        "VIF": np.round(np.diag(np.linalg.inv(corr)), 2)})
    vif.to_csv(OUT_DIR / "vif.csv", index=False)

    s = np.linalg.svd(X_train[CONTINUOUS].values, compute_uv=False)
    cond = pd.DataFrame([{
        "matrix": "continuous features (train)",
        "largest_singular_value": round(s[0], 2),
        "smallest_singular_value": round(s[-1], 2),
        "condition_number": round(s[0] / s[-1], 2),
    }])
    cond.to_csv(OUT_DIR / "svd_condition.csv", index=False)

    models = {
        "OLS": LinearRegression(),
        "Ridge (L2)": RidgeCV(alphas=ALPHAS),
        "Lasso (L1)": LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=20000),
        "ElasticNet": ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95], cv=5,
                                   random_state=RANDOM_STATE, max_iter=20000),
    }
    metrics, coefs = [], {}
    for name, est in models.items():
        est.fit(X_train, yt)
        pred = est.predict(X_test)
        metrics.append({
            "model": name,
            "R2_test": round(r2_score(ye, pred), 2),
            "RMSE_test": round(np.sqrt(mean_squared_error(ye, pred)), 2),
            "nonzero_coefficients": int(np.sum(np.abs(np.ravel(est.coef_)) > 1e-8)),
            "chosen_alpha": round(float(getattr(est, "alpha_", 0.0)), 4),
            "chosen_l1_ratio": round(float(est.l1_ratio_), 2) if hasattr(est, "l1_ratio_") else np.nan,
        })
        coefs[name] = np.ravel(est.coef_)

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(OUT_DIR / "regression_metrics.csv", index=False)
    pd.DataFrame(coefs, index=X_train.columns).round(2) \
        .rename_axis("feature").to_csv(OUT_DIR / "regression_coefficients.csv")
    return metrics, vif, cond


def classification(X_train, X_test, y_train, y_test):
    # High vs low popularity. CV on training data, one evaluation on test data."
    yt = (y_train["pop_class"] == "high").astype(int).values
    ye = (y_test["pop_class"] == "high").astype(int).values

    models = {
        "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
        "LDA": LinearDiscriminantAnalysis(),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12,
                                                random_state=RANDOM_STATE, n_jobs=-1),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows, cms, rocs = [], [], []
    for name, clf in models.items():
        cv_acc = cross_val_score(clf, X_train, yt, cv=cv, scoring="accuracy")
        cv_auc = cross_val_score(clf, X_train, yt, cv=cv, scoring="roc_auc")

        clf.fit(X_train, yt)
        pred = clf.predict(X_test)
        proba = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(ye, proba)

        rows.append({
            "model": name,
            "cv_accuracy_mean": round(cv_acc.mean(), 2),
            "cv_accuracy_std": round(cv_acc.std(), 2),
            "cv_ROC_AUC_mean": round(cv_auc.mean(), 2),
            "test_accuracy": round(accuracy_score(ye, pred), 2),
            "test_macro_F1": round(f1_score(ye, pred, average="macro"), 2),
            "test_ROC_AUC": round(roc_auc_score(ye, proba), 2),
        })
        cm = confusion_matrix(ye, pred)
        cms.append(pd.DataFrame(cm, index=["actual_low", "actual_high"],
                                columns=["pred_low", "pred_high"]).assign(model=name))
        rocs.append(pd.DataFrame({"model": name, "fpr": np.round(fpr, 4), "tpr": np.round(tpr, 4)}))
        print(f"  {name}: test accuracy {rows[-1]['test_accuracy']}, AUC {rows[-1]['test_ROC_AUC']}")

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT_DIR / "classification_metrics.csv", index=False)
    pd.concat(cms).to_csv(OUT_DIR / "confusion_matrices.csv")
    pd.concat(rocs).to_csv(OUT_DIR / "roc_curves.csv", index=False)
    return metrics


def clustering(X_train, y_train):
    # k-means with k by silhouette, GMM with k by BIC. Both compared with genre group.
    Z = X_train.values
    genre = y_train["genre_group"].values
    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(Z), size=min(N_SILHOUETTE_SAMPLE, len(Z)), replace=False)

    km_rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Z)
        km_rows.append({"k": k, "inertia": round(km.inertia_, 2),
                        "silhouette": round(silhouette_score(Z[sample], km.labels_[sample]), 2)})
    km_df = pd.DataFrame(km_rows)
    best_k = int(km_df.loc[km_df["silhouette"].idxmax(), "k"])
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Z)

    gmm_rows = []
    for k in K_RANGE:
        g = GaussianMixture(n_components=k, covariance_type="full", max_iter=200,
                            random_state=RANDOM_STATE).fit(Z)
        gmm_rows.append({"k": k, "BIC": round(g.bic(Z), 2)})
    gmm_df = pd.DataFrame(gmm_rows)
    best_g = int(gmm_df.loc[gmm_df["BIC"].idxmin(), "k"])
    gmm = GaussianMixture(n_components=best_g, covariance_type="full", max_iter=200,
                          n_init=3, random_state=RANDOM_STATE).fit(Z)
    gmm_labels = gmm.predict(Z)

    summary = pd.DataFrame([
        {"method": f"KMeans (k={best_k})",
         "silhouette_sample": round(silhouette_score(Z[sample], km.labels_[sample]), 2),
         "ARI_vs_genre_group": round(adjusted_rand_score(genre, km.labels_), 2)},
        {"method": f"GMM/EM (k={best_g})",
         "silhouette_sample": round(silhouette_score(Z[sample], gmm_labels[sample]), 2),
         "ARI_vs_genre_group": round(adjusted_rand_score(genre, gmm_labels), 2)},
    ])
    km_df.to_csv(OUT_DIR / "kmeans_k_selection.csv", index=False)
    gmm_df.to_csv(OUT_DIR / "gmm_bic.csv", index=False)
    summary.to_csv(OUT_DIR / "clustering_summary.csv", index=False)
    return summary


def lda_projection(X_train, X_test, y_train, y_test):
    # 2-D LDA projection of genre groups, fit on training data. Used by the front end plot.
    lda = LinearDiscriminantAnalysis(n_components=2).fit(X_train, y_train["genre_group"])

    train_out = pd.concat([
        pd.DataFrame(lda.transform(X_train), columns=["LD1", "LD2"]),
        y_train[HOVER_COLS].reset_index(drop=True),
    ], axis=1)
    test_out = pd.concat([
        pd.DataFrame(lda.transform(X_test), columns=["LD1", "LD2"]),
        y_test[HOVER_COLS].reset_index(drop=True),
    ], axis=1)
    train_out.to_csv(OUT_DIR / "lda_projection.csv", index=False)
    test_out.to_csv(OUT_DIR / "lda_test_projection.csv", index=False)

    return pd.DataFrame({"component": ["LD1", "LD2"],
                         "explained_variance_ratio": lda.explained_variance_ratio_[:2].round(2)})


def outliers(X_train, raw_train):
    # Isolation Forest. Flagged and reported by genre group, never removed.
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=RANDOM_STATE)
    flag = iso.fit_predict(X_train.values) == -1
    by_genre = (raw_train.assign(iso_outlier=flag)
                .loc[lambda d: d["iso_outlier"]]
                .groupby("genre_group").size()
                .sort_values(ascending=False)
                .rename("flagged_tracks").reset_index())
    by_genre.to_csv(OUT_DIR / "isolation_forest_by_genre.csv", index=False)
    return flag.mean()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, raw_train = load()
    print(f"Train {X_train.shape}, test {X_test.shape}")

    h = hypothesis_tests(raw_train)
    h.to_csv(OUT_DIR / "hypothesis_tests.csv", index=False)
    print("\nHypothesis tests\n" + h.to_string(index=False))

    print("\nSimilarity")
    similarity(X_train, y_train)
    print(f"Covariance, correlation, group distances, and Mahalanobis saved to {OUT_DIR}/")

    print("\nRegression")
    reg, vif, cond = regression(X_train, X_test, y_train, y_test)
    print(reg.to_string(index=False))
    print(vif.to_string(index=False))
    print(cond.to_string(index=False))

    print("\nClassification")
    clf = classification(X_train, X_test, y_train, y_test)
    print(clf.to_string(index=False))

    print("\nClustering")
    clu = clustering(X_train, y_train)
    print(clu.to_string(index=False))

    print("\nLDA projection")
    lda = lda_projection(X_train, X_test, y_train, y_test)
    print(lda.to_string(index=False))

    print("\nOutliers")
    rate = outliers(X_train, raw_train)
    print(f"Isolation Forest flagged {100 * rate:.2f}% of training tracks")
    print(f"\nOutputs in: {OUT_DIR}/")


if __name__ == "__main__":
    main()