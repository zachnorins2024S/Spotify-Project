"""
export for the dashboard frontend

Run from the backend folder after models.py has finished. Writes two things
One being the data/dataset.csv. It is one row per track and genre, with cleaned track values. Both
the Overview and Genre Explorer pages read this file. The second is
analysis/*.csv. It is the results for the Analysis Results page. The page shows a
waiting message for any file that is missing.

Analysis files that are not produced yet (clustering, permutation test, outliers)
are skipped, and the page shows its waiting message for them.
"""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("processed")
ANALYSIS_DIR = PROCESSED_DIR / "analysis"
MODEL_DIR = PROCESSED_DIR / "model_input"
FRONTEND_DIR = Path("../spotify-dashboard-frontend")
DASHBOARD_DATA_PATH = FRONTEND_DIR / "data" / "dataset.csv"
FRONTEND_ANALYSIS = FRONTEND_DIR / "analysis"

EXPORT_COLUMNS = [
    "track_id", "track_genre", "track_name", "artists", "album_name",
    "popularity", "duration_ms", "duration_min", "explicit",
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
    "time_signature",
    "flag_popularity_conflict", "flag_popularity_zero",
    "flag_tempo_imputed", "flag_time_signature_unusual", "iqr_flag_any",
]


# Track data for Overview and Genre Explorer
def build_track_export(processed_dir):
    #Join the track genre pairs to the cleaned track table."""
    tracks = pd.read_csv(processed_dir / "clean_tracks.csv")
    track_genres = pd.read_csv(processed_dir / "track_genres.csv")

    merged = track_genres.merge(tracks, on="track_id", how="inner", validate="many_to_one")
    missing_cols = [c for c in EXPORT_COLUMNS if c not in merged.columns]
    if missing_cols:
        raise ValueError(f"Cleaned outputs are missing columns: {missing_cols}")

    if len(merged) != len(track_genres):
        raise ValueError(
            f"Join dropped rows: {len(track_genres):,} track-genre pairs became {len(merged):,}. "
            "Some track_id values in track_genres.csv are not in clean_tracks.csv."
        )
    return merged[EXPORT_COLUMNS].sort_values(["track_genre", "track_id"]).reset_index(drop=True)


# Analysis results for the Analysis Results page
def copy_as_is(name):
    src = ANALYSIS_DIR / name
    if src.exists():
        pd.read_csv(src).to_csv(FRONTEND_ANALYSIS / name, index=False)
        print(f"  analysis/{name}")
    else:
        print(f"  skipped {name} (not produced yet)")


def export_qq():
    #Standardize observed quantiles per feature and stage so y = x is the normal reference
    qq = pd.read_csv(ANALYSIS_DIR / "normality_qq_points.csv")
    qq["observed_quantile"] = qq.groupby(["feature", "stage"])["observed_quantile"] \
        .transform(lambda s: (s - s.mean()) / s.std())
    qq.to_csv(FRONTEND_ANALYSIS / "normality_qq_points.csv", index=False)
    print("  analysis/normality_qq_points.csv (standardized)")


def export_lda():
    lda = pd.read_csv(ANALYSIS_DIR / "lda_projection.csv") \
        .rename(columns={"LD1": "component_1", "LD2": "component_2"})
    lda.to_csv(FRONTEND_ANALYSIS / "lda_projection.csv", index=False)
    print("  analysis/lda_projection.csv")


def export_classifier():
    #One metrics row and a long form confusion matrix, for the classifier with the best test macro-F1
    metrics = pd.read_csv(ANALYSIS_DIR / "classification_metrics.csv")
    best = metrics.loc[metrics["test_macro_F1"].idxmax()]
    y_test = pd.read_csv(MODEL_DIR / "y_test.csv")
    baseline = y_test["pop_class"].value_counts(normalize=True).max()

    pd.DataFrame([{
        "model": best["model"],
        "accuracy": best["test_accuracy"],
        "macro_f1": best["test_macro_F1"],
        "baseline_accuracy": round(float(baseline), 2),
    }]).to_csv(FRONTEND_ANALYSIS / "model_metrics.csv", index=False)

    cms = pd.read_csv(ANALYSIS_DIR / "confusion_matrices.csv", index_col=0)
    cm = cms[cms["model"] == best["model"]].drop(columns="model")
    rows = [{"actual": a.replace("actual_", ""),
             "predicted": p.replace("pred_", ""),
             "count": int(n)}
            for a, row in cm.iterrows() for p, n in row.items()]
    pd.DataFrame(rows).to_csv(FRONTEND_ANALYSIS / "confusion_matrix.csv", index=False)
    print(f"  analysis/model_metrics.csv and confusion_matrix.csv ({best['model']})")


def export_analysis():
    FRONTEND_ANALYSIS.mkdir(parents=True, exist_ok=True)
    copy_as_is("normality_tests.csv")
    export_qq()
    copy_as_is("pca_variance.csv")
    copy_as_is("pca_projection.csv")
    export_lda()
    export_classifier()


def main():
    DASHBOARD_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    export = build_track_export(PROCESSED_DIR)
    export.to_csv(DASHBOARD_DATA_PATH, index=False)
    print(f"Track data: {DASHBOARD_DATA_PATH}")
    print(f"  track-genre rows: {len(export):,}")
    print(f"  unique tracks:    {export['track_id'].nunique():,}")
    print(f"  genres:           {export['track_genre'].nunique():,}")

    print("\nAnalysis results:")
    export_analysis()
    print(f"\nFrontend folder: {FRONTEND_DIR}/")


if __name__ == "__main__":
    main()
