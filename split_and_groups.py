"""
genre groups and grouped,train/test split.

Runs before any scaling, log transform, PCA, LDA, normality test, or model, so
that those steps learn only from the training split.

Steps
1. Map each genre to a documented group (genre_groups.py).
2. Give each track one genre group (genre_groups.py).
3. Define the popularity class. This would be high if popularity > median of rated tracks,
   low otherwise. Unrated tracks (popularity 0) are excluded from the
   classification task and saved separately.
4. Split with StratifiedGroupKFold. They are stratified on the popularity class and
   grouped by track_id, so no track is in both sets. Test set is one fold
   of 5, about 20%.
5. Check that the splits do not overlap and that the class proportions match.
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from genre_groups import GENRE_TO_GROUP, OTHER_GROUP

PROCESSED_DIR = Path("processed")
SPLIT_DIR = PROCESSED_DIR / "split"
RANDOM_STATE = 42
N_FOLDS = 5


def map_genre_group(track_genres: pd.DataFrame):
    # Add a group to every track genre row. Return the rows and the unmapped list.
    genres = track_genres.copy()
    genres["genre_group"] = genres["track_genre"].map(GENRE_TO_GROUP)
    unmapped = sorted(genres.loc[genres["genre_group"].isna(), "track_genre"].unique())
    genres["genre_group"] = genres["genre_group"].fillna(OTHER_GROUP)
    return genres, unmapped


def track_primary_group(genres: pd.DataFrame) -> pd.Series:
    # One group per track. The most frequent group among its genres, ties then done by alphabetical order.
    counts = genres.groupby(["track_id", "genre_group"]).size().rename("n").reset_index()
    counts = counts.sort_values(["track_id", "n", "genre_group"], ascending=[True, False, True])
    return counts.drop_duplicates("track_id").set_index("track_id")["genre_group"]


def main():
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    tracks = pd.read_csv(PROCESSED_DIR / "clean_tracks.csv")
    track_genres = pd.read_csv(PROCESSED_DIR / "track_genres.csv")

    genres, unmapped = map_genre_group(track_genres)
    genres.to_csv(SPLIT_DIR / "track_genres_with_group.csv", index=False)
    pd.DataFrame({"track_genre": unmapped}).to_csv(SPLIT_DIR / "unmapped_genres.csv", index=False)
    pd.DataFrame(sorted(GENRE_TO_GROUP.items()), columns=["track_genre", "genre_group"]) \
        .to_csv(SPLIT_DIR / "genre_group_map.csv", index=False)

    tracks["genre_group"] = tracks["track_id"].map(track_primary_group(genres))

    # Popularity class, using rated tracks only
    rated = tracks[tracks["popularity"] > 0].copy()
    unrated = tracks[tracks["popularity"] <= 0].copy()
    median_popularity = float(rated["popularity"].median())
    rated["pop_class"] = (rated["popularity"] > median_popularity).map({True: "high", False: "low"})

    # Grouped, stratified split on the rated tracks
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y = rated["pop_class"]
    groups = rated["track_id"]
    train_idx, test_idx = next(cv.split(rated, y, groups))
    train = rated.iloc[train_idx].copy()
    test = rated.iloc[test_idx].copy()
    train["split"] = "train"
    test["split"] = "test"

    # Checks
    overlap = set(train["track_id"]) & set(test["track_id"])
    if overlap:
        raise ValueError(f"{len(overlap)} track IDs appear in both splits")
    if train["track_id"].duplicated().any() or test["track_id"].duplicated().any():
        raise ValueError("A track ID appears twice within a split")

    def class_share(frame):
        return frame["pop_class"].value_counts(normalize=True).round(4).to_dict()

    summary = {
        "random_state": RANDOM_STATE,
        "n_folds": N_FOLDS,
        "test_fraction_from_fold": round(1 / N_FOLDS, 2),
        "tracks_in_clean_table": int(len(tracks)),
        "unrated_tracks_excluded_from_split": int(len(unrated)),
        "rated_tracks_split": int(len(rated)),
        "popularity_median_rated": median_popularity,
        "popularity_class_rule": "high if popularity > rated median, else low",
        "train_tracks": int(len(train)),
        "test_tracks": int(len(test)),
        "train_class_share": class_share(train),
        "test_class_share": class_share(test),
        "track_overlap_between_splits": len(overlap),
        "unmapped_genres": unmapped,
        "group_rule": "most frequent genre group among the track's genres; ties go to alphabetically first group",
        "track_count_by_group_train": train["genre_group"].value_counts().to_dict(),
        "track_count_by_group_test": test["genre_group"].value_counts().to_dict(),
    }
    with open(SPLIT_DIR / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    # Outputs
    train.to_csv(SPLIT_DIR / "train_tracks.csv", index=False)
    test.to_csv(SPLIT_DIR / "test_tracks.csv", index=False)
    unrated.assign(split="excluded_unrated").to_csv(SPLIT_DIR / "unrated_tracks.csv", index=False)

    train_ids, test_ids = set(train["track_id"]), set(test["track_id"])
    genres_out = genres.assign(split=genres["track_id"].map(
        lambda t: "train" if t in train_ids else "test" if t in test_ids else "excluded_unrated"))
    genres_out.to_csv(SPLIT_DIR / "track_genres_split.csv", index=False)

    print(f"Rated tracks split:       {len(rated):,}  (unrated excluded: {len(unrated):,})")
    print(f"Train / test tracks:      {len(train):,} / {len(test):,}")
    print(f"Track overlap:            {len(overlap)}")
    print(f"Popularity median (rated): {median_popularity}")
    print(f"Train high share:         {summary['train_class_share'].get('high')}")
    print(f"Test high share:          {summary['test_class_share'].get('high')}")
    print(f"Unmapped genres to Other: {len(unmapped)}")
    print(f"Outputs in:               {SPLIT_DIR}/")


if __name__ == "__main__":
    main()