"""
back end inspection and cleaning

The inspection runs first and changes nothing. It saves any data rows with
 problems so they can be reviewed along with documented

Standardization, log1p, PCA, normality tests, and models are not part of this
file. They are fit later on training splits only

Steps:
1. Inspect: count rows with null artists, album, or track name, and track IDs whose
   rows disagree. Save the evidence files with nothing beging removed here
2. Remove null text rows, exact duplicates, and track IDs that disagree on anything but popularity
3. Keep popularity conflicts. Each track gets the median of its copies and a flag
4. Remove duration <= 0. Replace tempo <= 0 with the median positive tempo
5. Check the range rules. Remove any violations
6. Build the track table, genre table, flags, IQR outlier bounds, descriptive stats,
   frequency tables, and the genre summary. Write the outputs and the audit log
"""

import json
from pathlib import Path

import pandas as pd

INPUT_PATH = Path("spotify-tracks-dataset-detailed.csv")
OUTPUT_DIR = Path("processed")

EXPECTED_COLUMNS = [
    "track_id", "artists", "album_name", "track_name", "popularity",
    "duration_ms", "explicit", "danceability", "energy", "key", "loudness",
    "mode", "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo", "time_signature", "track_genre",
]
NUMERIC_FEATURES = [
    "popularity", "duration_ms", "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness",
    "valence", "tempo",
]
IDENTITY_TEXT = ["artists", "album_name", "track_name"]
COMPARE_COLS = NUMERIC_FEATURES + IDENTITY_TEXT
OTHER_COMPARE_COLS = [c for c in COMPARE_COLS if c != "popularity"]
UNIT_INTERVAL_FEATURES = [
    "danceability", "energy", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence",
]
TYPICAL_TIME_SIGNATURES = [3, 4, 5, 6, 7]
IQR_MULTIPLIER = 1.5
KEY_NAMES = {0: "C", 1: "C#", 2: "D", 3: "D#", 4: "E", 5: "F",
             6: "F#", 7: "G", 8: "G#", 9: "A", 10: "A#", 11: "B"}
MODE_NAMES = {0: "Minor", 1: "Major"}

DECISIONS = [
    "Rows with a null artists, album_name, or track_name are removed. A placeholder "
    "would make an incomplete track look valid. In the current data this is one "
    "record with duration 0 and popularity 0.",
    "Exact duplicate rows are removed (proposal: remove repeated entries).",
    "Track IDs whose rows disagree on any non-popularity column are excluded and saved "
    "to other_conflict_rows.csv. The inspection found none, so this rule should remove nothing.",
    "Track IDs whose rows disagree only on popularity are kept as one track. Popularity "
    "is set to the median of the copies, and flag_popularity_conflict is set to True. "
    "The copies are saved to popularity_conflict_rows.csv. The copies were probably "
    "collected at different times, so the median is a reasonable single value. With two "
    "copies the median is their mean, which can be a .5 value.",
    "All genre labels for kept tracks are kept in track_genres.csv.",
    "Rows with duration_ms <= 0 are removed (proposal: duration of 0 is a data error).",
    "tempo <= 0 is treated as missing and replaced with the median of the positive tempo "
    "values (proposal: missing numeric values are replaced with the median). Flagged in "
    "flag_tempo_imputed.",
    "Rows failing the other range rules (popularity 0-100, unit-interval features 0-1, "
    "key 0-11, mode 0 or 1) are removed. These are expected to be zero.",
    "popularity == 0 is kept and flagged in flag_popularity_zero, since it may mean "
    "unrated (proposal). Median popularity by genre uses rated tracks only; counts "
    "include all tracks.",
    "time_signature outside 3-7 is kept and flagged in flag_time_signature_unusual.",
    "IQR outliers (1.5 x IQR) are flagged in iqr_flag_* columns, not removed (proposal: "
    "flag outliers, remove only extreme errors).",
    "Track-level outputs have one row per track_id. Genre membership is kept in "
    "track_genres.csv because one track can belong to several genres.",
    "Standardization, log1p, PCA, LDA, normality tests, and models are not applied here. "
    "They are fit on training splits in later stages.",
]


def inspect_raw(raw, out_dir):
    #Saves the rows behind each problem and removes nothing
    null_rows = raw[raw[IDENTITY_TEXT].isna().any(axis=1)]
    null_rows.to_csv(out_dir / "null_text_rows.csv", index=False)
    print(f"Rows with a null artists, album, or track name: {len(null_rows)}")

    nunique = raw.groupby("track_id")[COMPARE_COLS].nunique(dropna=False)
    conflict_ids = nunique.index[(nunique > 1).any(axis=1)]
    raw[raw["track_id"].isin(conflict_ids)].sort_values("track_id") \
        .to_csv(out_dir / "conflicting_track_rows.csv", index=False)
    per_column = (nunique.loc[conflict_ids] > 1).sum()
    print(f"Track IDs with conflicting values: {len(conflict_ids)}")
    print(per_column[per_column > 0].to_string())

    return {"null_text_rows": int(len(null_rows)),
            "conflicting_track_ids": int(len(conflict_ids))}


def remove_rows(frame, mask, reason, removed_parts, log):
    #Drop rows where mask is True and record them with a reason
    dropped = frame[mask].copy()
    dropped.insert(0, "reason", reason)
    removed_parts.append(dropped)
    log["steps"][reason] = len(dropped)
    return frame[~mask].copy()


def clean_rows(raw, log, removed_parts):
    #Removals, popularity conflicts kept, with tempo"
    df = raw[EXPECTED_COLUMNS].copy()

    df = remove_rows(df, df[IDENTITY_TEXT].isna().any(axis=1),
                     "null artists/album_name/track_name", removed_parts, log)

    df = remove_rows(df, df.duplicated(keep="first"), "exact duplicate row", removed_parts, log)

    # Track IDs that disagree on not the popularity columns (expected none)
    other_nunique = df.groupby("track_id")[OTHER_COMPARE_COLS].nunique(dropna=False)
    other_conflict_ids = other_nunique.index[(other_nunique > 1).any(axis=1)]
    other_mask = df["track_id"].isin(other_conflict_ids)
    log["track_ids_with_non_popularity_conflicts"] = int(len(other_conflict_ids))
    df[other_mask].to_csv(OUTPUT_DIR / "other_conflict_rows.csv", index=False)
    df = remove_rows(df, other_mask, "track_id with conflicting non-popularity values",
                     removed_parts, log)

    # Track IDs that disagree only on popularity and use the median
    # Popularity becomes float first, because a median of two copies can be .5
    df["popularity"] = df["popularity"].astype(float)
    pop_nunique = df.groupby("track_id")["popularity"].nunique(dropna=False)
    pop_conflict_ids = pop_nunique.index[pop_nunique > 1]
    pop_conflict_mask = df["track_id"].isin(pop_conflict_ids)
    pop_median = df.groupby("track_id")["popularity"].median()

    log["track_ids_with_popularity_conflicts"] = int(len(pop_conflict_ids))
    log["popularity_conflict_ids_with_half_point_median"] = int(
        (pop_median.loc[pop_conflict_ids] % 1 != 0).sum())
    df[pop_conflict_mask].sort_values("track_id") \
        .to_csv(OUTPUT_DIR / "popularity_conflict_rows.csv", index=False)

    df["flag_popularity_conflict"] = pop_conflict_mask
    df.loc[pop_conflict_mask, "popularity"] = df.loc[pop_conflict_mask, "track_id"].map(pop_median)
    log["steps"]["popularity conflicts set to median (kept)"] = int(len(pop_conflict_ids))

    df = remove_rows(df, df["duration_ms"] <= 0, "duration_ms <= 0", removed_parts, log)

    # Replaces with the median of positive tempos
    bad_tempo = df["tempo"] <= 0
    df["flag_tempo_imputed"] = bad_tempo
    tempo_median = float(df.loc[~bad_tempo, "tempo"].median())
    df.loc[bad_tempo, "tempo"] = tempo_median
    log["steps"]["tempo <= 0 replaced with median (kept)"] = int(bad_tempo.sum())
    log["tempo_median_used"] = tempo_median

    # Remaining range rules
    range_mask = (~df["popularity"].between(0, 100)
                  | ~df["key"].between(0, 11)
                  | ~df["mode"].isin([0, 1]))
    for col in UNIT_INTERVAL_FEATURES:
        range_mask |= ~df[col].between(0, 1)
    df = remove_rows(df, range_mask, "other range rule violation", removed_parts, log)

    return df


def describe_numeric(frame):
    desc = frame[NUMERIC_FEATURES].describe().T
    desc["skewness"] = frame[NUMERIC_FEATURES].skew()
    return desc.round(4).rename_axis("feature").reset_index()


def frequency_table(series, variable, labels=None):
    counts = series.value_counts().sort_index()
    out = pd.DataFrame({
        "variable": variable,
        "category": counts.index,
        "count": counts.values,
        "percent": (counts.values / counts.sum() * 100).round(2),
    })
    if labels:
        out["label"] = out["category"].map(labels).fillna(out["category"].astype(str))
    return out


def build_outputs(df, raw, removed_parts, log):
    #Track table, genre table, flags, IQR bounds, summaries, and the log"""
    tracks = (df.drop(columns="track_genre")
                .drop_duplicates(subset="track_id", keep="first")
                .reset_index(drop=True))
    track_genres = df[["track_id", "track_genre"]].drop_duplicates().reset_index(drop=True)

    # Flags and derived columns: flags only, nothing removed
    tracks["duration_min"] = tracks["duration_ms"] / 60_000
    tracks["flag_popularity_zero"] = tracks["popularity"].eq(0)
    tracks["flag_time_signature_unusual"] = ~tracks["time_signature"].isin(TYPICAL_TIME_SIGNATURES)

    iqr_rows = []
    for col in NUMERIC_FEATURES:
        q1, q3 = tracks[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - IQR_MULTIPLIER * iqr
        upper = q3 + IQR_MULTIPLIER * iqr
        flagged = (tracks[col] < lower) | (tracks[col] > upper)
        tracks[f"iqr_flag_{col}"] = flagged
        iqr_rows.append({
            "feature": col, "q1": q1, "q3": q3, "iqr": iqr,
            "lower_bound": lower, "upper_bound": upper,
            "n_flagged": int(flagged.sum()),
            "pct_flagged": round(100 * flagged.mean(), 2),
        })
    tracks["iqr_flag_any"] = tracks[[f"iqr_flag_{c}" for c in NUMERIC_FEATURES]].any(axis=1)

    desc_raw = describe_numeric(raw)
    desc_clean = describe_numeric(tracks)
    iqr_summary = pd.DataFrame(iqr_rows)

    freq = pd.concat([
        frequency_table(tracks["explicit"], "explicit"),
        frequency_table(tracks["key"], "key", KEY_NAMES),
        frequency_table(tracks["mode"], "mode", MODE_NAMES),
        frequency_table(tracks["time_signature"], "time_signature"),
        frequency_table(track_genres["track_genre"], "track_genre"),
    ], ignore_index=True)

    merged = track_genres.merge(
        tracks[["track_id", "popularity", "flag_popularity_zero"]], on="track_id", how="inner")
    counts = merged.groupby("track_genre").agg(
        track_count=("track_id", "nunique"),
        zero_popularity_count=("flag_popularity_zero", "sum"),
    )
    rated_median = (merged[~merged["flag_popularity_zero"]]
                    .groupby("track_genre")["popularity"].median()
                    .rename("median_popularity_rated"))
    genre_summary = (counts.join(rated_median).round(2).reset_index()
                           .sort_values("track_count", ascending=False))

    removed_all = pd.concat(removed_parts, ignore_index=True)
    removed_all.to_csv(OUTPUT_DIR / "removed_rows.csv", index=False)
    tracks.to_csv(OUTPUT_DIR / "clean_tracks.csv", index=False)
    track_genres.to_csv(OUTPUT_DIR / "track_genres.csv", index=False)
    desc_raw.to_csv(OUTPUT_DIR / "descriptive_stats_raw.csv", index=False)
    desc_clean.to_csv(OUTPUT_DIR / "descriptive_stats_clean.csv", index=False)
    iqr_summary.to_csv(OUTPUT_DIR / "iqr_outlier_summary.csv", index=False)
    freq.to_csv(OUTPUT_DIR / "categorical_frequencies.csv", index=False)
    genre_summary.to_csv(OUTPUT_DIR / "genre_summary.csv", index=False)

    log["rows_removed_total"] = int(len(removed_all))
    log["rows_after_row_cleaning"] = int(len(df))
    log["clean_unique_tracks"] = int(len(tracks))
    log["clean_track_genre_pairs"] = int(len(track_genres))
    log["flag_counts"] = {
        "popularity_conflict": int(tracks["flag_popularity_conflict"].sum()),
        "popularity_zero": int(tracks["flag_popularity_zero"].sum()),
        "time_signature_unusual": int(tracks["flag_time_signature_unusual"].sum()),
        "tempo_imputed": int(tracks["flag_tempo_imputed"].sum()),
        "iqr_any_numeric_feature": int(tracks["iqr_flag_any"].sum()),
    }
    with open(OUTPUT_DIR / "cleaning_log.json", "w") as f:
        json.dump(log, f, indent=2, default=str)

    return tracks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(INPUT_PATH)
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}")

    log = {"decisions": DECISIONS, "steps": {}, "raw_rows": len(raw),
           "raw_unique_track_ids": int(raw["track_id"].nunique()),
           "dropped_unexpected_columns": [c for c in raw.columns if c not in EXPECTED_COLUMNS]}
    removed_parts = []

    print("Inspection (read-only)")
    log["inspection"] = inspect_raw(raw, OUTPUT_DIR)

    print("\nCleaning")
    df = clean_rows(raw, log, removed_parts)
    tracks = build_outputs(df, raw, removed_parts, log)

    print(f"Raw rows:                     {log['raw_rows']:,}")
    print(f"Rows removed:                 {log['rows_removed_total']:,}")
    print(f"Popularity conflicts kept:    {log['track_ids_with_popularity_conflicts']:,}")
    print(f"Clean unique tracks:          {log['clean_unique_tracks']:,}")
    print(f"Clean track-genre pairs:      {log['clean_track_genre_pairs']:,}")
    print(f"Outputs and log written to:   {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()