"""
documented broader genre groups.

The dataset has 114 labels. Classification and LDA need
a smaller set of groups. Each raw genre maps to exactly one group below. Any
genre not listed is assigned to "Other" and written to unmapped_genres.csv, so
nothing is dropped without a signal.

(Multiple genre tracks).A track can carry several genres. Its group is the group
that appears most often among its genres. Ties go to the alphabetically first
group name. This rule is written to the split summary.
"""

GENRE_GROUPS = {
    "Rock": [
        "alt-rock", "alternative", "british", "garage", "goth", "grunge", "guitar",
        "hard-rock", "indie", "indie-pop", "j-rock", "power-pop", "psych-rock",
        "punk-rock", "rock", "rock-n-roll", "rockabilly", "emo", "songwriter",
        "singer-songwriter",
    ],
    "Metal": [
        "black-metal", "death-metal", "grindcore", "hardcore", "heavy-metal",
        "industrial", "metal", "metalcore", "punk",
    ],
    "Pop": [
        "cantopop", "j-idol", "j-pop", "k-pop", "mandopop", "pop", "pop-film",
        "synth-pop", "disney", "show-tunes", "happy", "party", "romance",
    ],
    "Hip-Hop & R&B": [
        "hip-hop", "r-n-b", "soul", "groove", "funk", "gospel", "dancehall",
    ],
    "Electronic & Dance": [
        "breakbeat", "chicago-house", "club", "dance", "deep-house", "detroit-techno",
        "drum-and-bass", "dub", "dubstep", "edm", "electro", "electronic", "garage-house",
        "hardstyle", "house", "idm", "j-dance", "minimal-techno", "post-dubstep",
        "progressive-house", "techno", "trance", "trip-hop",
    ],
    "Latin & World": [
        "afrobeat", "brazil", "forro", "french", "german", "indian", "iranian",
        "latin", "latino", "malay", "mpb", "pagode", "reggae", "reggaeton", "salsa",
        "samba", "sertanejo", "spanish", "swedish", "tango", "turkish", "world-music",
        "ska",
    ],
    "Folk & Country": [
        "acoustic", "bluegrass", "country", "folk", "honky-tonk",
    ],
    "Jazz & Blues": [
        "blues", "jazz",
    ],
    "Classical & Instrumental": [
        "classical", "opera", "piano",
    ],
    "Mood & Other": [
        "ambient", "anime", "chill", "children", "comedy", "kids", "new-age",
        "sad", "sleep", "study", "disco",
    ],
}

# Build lookup. A genre listed twice is an error, so check for it.
GENRE_TO_GROUP = {}
for group, genres in GENRE_GROUPS.items():
    for genre in genres:
        if genre in GENRE_TO_GROUP and GENRE_TO_GROUP[genre] != group:
            raise ValueError(f"Genre '{genre}' is listed in two groups")
        GENRE_TO_GROUP[genre] = group

OTHER_GROUP = "Other"