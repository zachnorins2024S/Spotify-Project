"""Spotify Genre Explorer: Dash frontend starter.

Run with: python app.py
Set SPOTIFY_CSV to use the downloaded Kaggle CSV. If the file is missing,
this app generates clearly labeled demo data so the UI can be explored.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update

from analysis_views import build_analysis_layout, empty_figure as analysis_empty_figure
from analysis_views import register_analysis_callbacks

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "data" / "dataset.csv"
CSV_PATH = Path(os.getenv("SPOTIFY_CSV", str(DEFAULT_CSV)))

NUMERIC_FEATURES = [
    "popularity", "duration_ms", "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]
FEATURE_LABELS = {
    "popularity": "Popularity", "duration_ms": "Duration (min)",
    "danceability": "Danceability", "energy": "Energy", "loudness": "Loudness",
    "speechiness": "Speechiness", "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness", "liveness": "Liveness",
    "valence": "Valence", "tempo": "Tempo (BPM)",
}
GREEN = "#18845B"
DARK = "#18303A"
MUTED = "#657780"


def make_demo_data(rows: int = 900) -> pd.DataFrame:
    """Create non-result demo rows for layout testing only."""
    rng = np.random.default_rng(17)
    genres = np.array(["pop", "rock", "jazz", "classical", "hip-hop", "electronic"])
    genre = rng.choice(genres, size=rows)
    energy = np.clip(rng.beta(2.0, 2.0, rows), 0, 1)
    duration = np.clip(rng.lognormal(mean=5.45, sigma=0.38, size=rows), 70, 900) * 1000
    popularity = np.clip(rng.normal(48, 20, rows), 0, 100).round().astype(int)
    explicit = rng.random(rows) < 0.16
    data = pd.DataFrame({
        "track_id": [f"demo-{i:05d}" for i in range(rows)],
        "track_name": [f"Demo track {i + 1}" for i in range(rows)],
        "artists": [f"Demo artist {i % 110 + 1}" for i in range(rows)],
        "track_genre": genre,
        "popularity": popularity,
        "duration_ms": duration.astype(int),
        "danceability": np.clip(energy * 0.55 + rng.normal(0.25, 0.17, rows), 0, 1),
        "energy": energy,
        "loudness": np.clip(-22 + energy * 18 + rng.normal(0, 2.2, rows), -60, 1),
        "speechiness": np.clip(rng.beta(1.2, 8, rows), 0, 1),
        "acousticness": np.clip(rng.beta(1.3, 3.0, rows), 0, 1),
        "instrumentalness": np.clip(rng.beta(0.8, 5.0, rows), 0, 1),
        "liveness": np.clip(rng.beta(1.4, 7, rows), 0, 1),
        "valence": np.clip(rng.beta(2.0, 2.0, rows), 0, 1),
        "tempo": np.clip(rng.normal(120, 26, rows), 50, 220),
        "explicit": explicit,
        "key": rng.integers(0, 12, rows),
        "mode": rng.integers(0, 2, rows),
        "time_signature": rng.choice([3, 4, 5], rows, p=[0.08, 0.86, 0.06]),
    })
    return data


def load_data() -> tuple[pd.DataFrame, bool, str]:
    """Load the supplied CSV, or use a labeled demo dataset if it is absent."""
    if not CSV_PATH.exists():
        return make_demo_data(), True, f"Demo data is showing. Add the Kaggle CSV at {DEFAULT_CSV.name} in the data folder, or set SPOTIFY_CSV."

    df = pd.read_csv(CSV_PATH, low_memory=False)
    # Normalize column names and support a common alternative genre column name.
    df.columns = [str(column).strip().lower() for column in df.columns]
    if "track_genre" not in df.columns and "genre" in df.columns:
        df = df.rename(columns={"genre": "track_genre"})
    if "track_genre" not in df.columns:
        df["track_genre"] = "Unknown"
    if "track_id" not in df.columns:
        df["track_id"] = [f"row-{i}" for i in range(len(df))]
    if "explicit" not in df.columns:
        df["explicit"] = False

    # Numeric conversion prevents malformed strings from breaking the plots.
    for column in NUMERIC_FEATURES:
        if column not in df.columns:
            df[column] = np.nan
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["track_genre"] = df["track_genre"].fillna("Unknown").astype(str)
    df["explicit"] = df["explicit"].map(_to_bool)
    df["duration_min"] = df["duration_ms"] / 60_000
    return df, False, f"Loaded {len(df):,} rows from {CSV_PATH.name}."


def _to_bool(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


DATA, USING_DEMO_DATA, DATA_MESSAGE = load_data()
if "duration_min" not in DATA.columns:
    DATA["duration_min"] = DATA["duration_ms"] / 60_000
GENRES = sorted(DATA["track_genre"].dropna().astype(str).unique().tolist(), key=str.casefold)
GENRE_COUNTS = DATA.groupby("track_genre")["track_id"].nunique().sort_values(ascending=False)
DEFAULT_COMPARE_GENRES = GENRE_COUNTS.head(4).index.tolist()
ANALYSIS_FEATURES = ["duration_ms", "popularity", "danceability", "energy", "loudness",
                     "speechiness", "acousticness", "instrumentalness", "liveness", "valence", "tempo"]


def filtered_rows(filters: dict | None) -> pd.DataFrame:
    filters = filters or {"genre": "All genres", "explicit": "All"}
    frame = DATA
    genre = filters.get("genre", "All genres")
    if genre != "All genres":
        frame = frame[frame["track_genre"].astype(str) == str(genre)]
    explicit = filters.get("explicit", "All")
    if explicit == "Explicit":
        frame = frame[frame["explicit"]]
    elif explicit == "Non-explicit":
        frame = frame[~frame["explicit"]]
    return frame.copy()


def unique_tracks(frame: pd.DataFrame) -> pd.DataFrame:
    """Use each track ID once for track-level summaries and distributions."""
    if frame.empty:
        return frame.copy()
    return frame.drop_duplicates(subset="track_id", keep="first").copy()


def metric_card(label: str, value: str, note: str = "") -> html.Div:
    return html.Div([
        html.Div(label, className="metric-label"),
        html.Div(value, className="metric-value"),
        html.Div(note, className="metric-note") if note else html.Div(),
    ], className="metric-card")


def empty_figure(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font={"size": 15, "color": MUTED})
    fig.update_layout(template="plotly_white", margin=dict(l=24, r=20, t=30, b=30), height=310)
    return fig


def overview_figures(frame: pd.DataFrame, tracks: pd.DataFrame):
    if frame.empty:
        empty = empty_figure("No tracks match these filters.")
        return empty, empty, empty

    # The dataset is balanced by genre, so popularity is more informative than row counts.
    genre_tracks = frame.drop_duplicates(["track_genre", "track_id"], keep="first")
    genre_summary = (genre_tracks.groupby("track_genre", dropna=False)
                     .agg(median_popularity=("popularity", "median"),
                          unique_tracks=("track_id", "nunique"))
                     .dropna(subset=["median_popularity"])
                     .sort_values("median_popularity", ascending=False)
                     .head(20).reset_index())
    if genre_summary.empty:
        genre_fig = empty_figure("Popularity values are unavailable.")
    else:
        genre_fig = px.bar(
            genre_summary.sort_values("median_popularity"),
            x="median_popularity", y="track_genre", orientation="h",
            color_discrete_sequence=[GREEN],
            custom_data=["unique_tracks"],
            title="Median popularity by genre (up to 20 genres)",
        )
        genre_fig.update_traces(hovertemplate=(
            "Genre: %{y}<br>Median popularity: %{x:.1f}<br>Unique tracks: %{customdata[0]}<extra></extra>"))
        genre_fig.update_layout(template="plotly_white", xaxis_title="Median popularity (0-100)",
                                yaxis_title="Genre", showlegend=False,
                                margin=dict(l=28, r=20, t=48, b=45), height=370)

    if tracks["popularity"].notna().any():
        popularity_fig = px.histogram(tracks.dropna(subset=["popularity"]), x="popularity", nbins=20,
                                      color_discrete_sequence=[GREEN])
        popularity_fig.update_layout(template="plotly_white", title="Popularity distribution", xaxis_title="Popularity score (0–100)",
                                     yaxis_title="Unique tracks", showlegend=False, margin=dict(l=28, r=20, t=48, b=45), height=310)
    else:
        popularity_fig = empty_figure("Popularity values are unavailable.")

    duration_values = tracks["duration_min"].dropna()
    if len(duration_values):
        main_range = duration_values[duration_values <= 15]
        long_tracks = duration_values[duration_values > 15]
        long_end = max(20, int(np.ceil(long_tracks.max() / 5) * 5)) if len(long_tracks) else 20
        duration_fig = make_subplots(
            rows=1, cols=2, shared_yaxes=False, horizontal_spacing=0.12,
            subplot_titles=("Typical range: 0-15 min", f"Long tracks: over 15 min (n={len(long_tracks):,})"),
        )
        duration_fig.add_trace(go.Histogram(
            x=main_range, xbins=dict(start=0, end=15, size=0.5),
            marker_color="#708B9B", name="0-15 min", showlegend=False,
            hovertemplate="Duration: %{x}<br>Unique tracks: %{y}<extra></extra>"), row=1, col=1)
        if len(long_tracks):
            duration_fig.add_trace(go.Histogram(
                x=long_tracks, xbins=dict(start=15, end=long_end, size=5),
                marker_color=GREEN, name="Over 15 min", showlegend=False,
                hovertemplate="Duration: %{x}<br>Unique tracks: %{y}<extra></extra>"), row=1, col=2)
        else:
            duration_fig.add_annotation(text="No tracks over 15 minutes", x=0.78, y=0.55,
                                        xref="paper", yref="paper", showarrow=False,
                                        font={"size": 13, "color": MUTED})
        duration_fig.update_xaxes(title_text="Duration (minutes)", range=[0, 15], dtick=2.5, row=1, col=1)
        duration_fig.update_xaxes(title_text="Duration (minutes)", range=[15, long_end], dtick=5, row=1, col=2)
        duration_fig.update_yaxes(title_text="Unique tracks", row=1, col=1)
        duration_fig.update_yaxes(title_text="Unique tracks", row=1, col=2)
        duration_fig.update_layout(template="plotly_white", title="Track duration distribution",
                                   margin=dict(l=35, r=20, t=70, b=50), height=360,
                                   bargap=0.06)
    else:
        duration_fig = empty_figure("Duration values are unavailable.")
    return genre_fig, popularity_fig, duration_fig


app = Dash(__name__, title="Spotify Genre Explorer")
server = app.server

overview_page = html.Div([
    html.Div([
        html.Div([
            html.Label("Genre", htmlFor="genre-filter"),
            dcc.Dropdown(
                id="genre-filter",
                options=[{"label": "All genres", "value": "All genres"}] + [
                    {"label": genre.replace("_", " ").title(), "value": genre} for genre in GENRES
                ],
                value="All genres", clearable=False, searchable=True,
            ),
        ], className="filter-field genre-field"),
        html.Div([
            html.Label("Explicit status", htmlFor="explicit-filter"),
            dcc.RadioItems(
                id="explicit-filter",
                options=[{"label": value, "value": value} for value in ["All", "Explicit", "Non-explicit"]],
                value="All", inline=True, className="radio-row",
            ),
        ], className="filter-field explicit-field"),
        html.Div([
            html.Button("Apply", id="apply-filter", n_clicks=0, className="button primary"),
            html.Button("Reset", id="reset-filter", n_clicks=0, className="button secondary"),
        ], className="filter-actions"),
    ], className="filter-bar"),
    html.Div(DATA_MESSAGE, id="data-status", className="data-status"),
    dcc.Store(id="applied-filters", data={"genre": "All genres", "explicit": "All"}),
    html.Section([
        html.Div(id="metric-cards", className="metric-grid"),
        html.Div([
            html.Div(dcc.Graph(id="genre-chart", config={"displayModeBar": False}), className="chart-card"),
            html.Div(dcc.Graph(id="popularity-chart", config={"displayModeBar": False}), className="chart-card"),
            html.Div(dcc.Graph(id="duration-chart", config={"displayModeBar": False}), className="chart-card"),
        ], className="chart-grid"),
        html.Div([
            html.Div([
                html.H2("Descriptive statistics"),
                html.P("Track-level summaries count each track ID once."),
                html.Div(id="stats-table"),
            ], className="stats-card"),
        ], className="stats-grid"),
    ], className="overview-content"),
], className="page-content")

genre_page = html.Div([
    html.Div([
        html.H2("Compare audio fingerprints"),
        html.P("Select a few genres and a feature to see how their tracks differ."),
    ], className="page-heading"),
    html.Div([
        html.Div([
            html.Label("Compare genres"),
            dcc.Dropdown(id="compare-genres", options=[
                {"label": g.replace("_", " ").title(), "value": g} for g in GENRES
            ], value=DEFAULT_COMPARE_GENRES, multi=True, placeholder="Choose up to four genres"),
        ], className="filter-field genre-field"),
        html.Div([
            html.Label("Explicit status"),
            dcc.RadioItems(id="genre-explicit", options=[
                {"label": v, "value": v} for v in ["All", "Explicit", "Non-explicit"]
            ], value="All", inline=True, className="radio-row"),
        ], className="filter-field explicit-field"),
        html.Div([
            html.Label("Audio feature"),
            dcc.Dropdown(id="audio-feature", options=[
                {"label": FEATURE_LABELS.get(f, f.title()), "value": f}
                for f in ["energy", "danceability", "valence", "loudness", "speechiness",
                          "acousticness", "instrumentalness", "liveness", "tempo"]
            ], value="energy", clearable=False),
        ], className="filter-field"),
        html.Div([
            html.Button("Apply", id="apply-genre-filter", n_clicks=0, className="button primary"),
            html.Button("Reset", id="reset-genre-filter", n_clicks=0, className="button secondary"),
        ], className="filter-actions"),
    ], className="filter-bar genre-filter-bar"),
    html.Div("Genre comparisons can include the same track under more than one genre.",
             id="genre-status", className="data-status"),
    dcc.Store(id="applied-genre-filters", data={"genres": DEFAULT_COMPARE_GENRES,
                                                  "explicit": "All", "feature": "energy"}),
    html.Div([
        html.Div(dcc.Graph(id="feature-boxplot", config={"displayModeBar": False}), className="chart-card"),
        html.Div(dcc.Graph(id="energy-valence-chart", config={"displayModeBar": False}), className="chart-card"),
        html.Div(dcc.Graph(id="musical-category-chart", config={"displayModeBar": False}), className="chart-card"),
        html.Div([
            html.H3("Popularity by genre"),
            html.Div(id="popularity-by-genre"),
        ], className="stats-card"),
    ], className="chart-grid compare-grid"),
], className="page-content")

app.layout = html.Div([
    html.Header([
        html.Div([
            html.Div("SPOTIFY GENRE EXPLORER", className="eyebrow"),
            html.H1("Explore the shape of a song"),
            html.P("Compare Spotify audio features across genres and inspect track popularity."),
        ], className="hero-copy"),
        html.Div("INTERACTIVE DASHBOARD", className="active-pill"),
    ], className="topbar"),
    dcc.Tabs(id="main-tabs", value="overview", className="main-tabs", children=[
        dcc.Tab(label="Overview", value="overview", className="main-tab", selected_className="selected",
                children=overview_page),
        dcc.Tab(label="Genre Explorer", value="genres", className="main-tab", selected_className="selected",
                children=genre_page),
        dcc.Tab(label="Analysis Results", value="results", className="main-tab", selected_className="selected",
                children=build_analysis_layout(ANALYSIS_FEATURES)),
    ]),
    html.Footer("Spotify Genre Explorer | Audio features and popularity", className="footer"),
], className="app-shell")


@app.callback(
    Output("applied-filters", "data"),
    Output("genre-filter", "value"),
    Output("explicit-filter", "value"),
    Input("apply-filter", "n_clicks"),
    Input("reset-filter", "n_clicks"),
    State("genre-filter", "value"),
    State("explicit-filter", "value"),
    prevent_initial_call=True,
)
def update_filters(_apply_clicks, _reset_clicks, selected_genre, selected_explicit):
    triggered = callback_context.triggered_id
    if triggered == "reset-filter":
        defaults = {"genre": "All genres", "explicit": "All"}
        return defaults, "All genres", "All"
    return {"genre": selected_genre or "All genres", "explicit": selected_explicit or "All"}, no_update, no_update


@app.callback(
    Output("metric-cards", "children"),
    Output("genre-chart", "figure"),
    Output("popularity-chart", "figure"),
    Output("duration-chart", "figure"),
    Output("stats-table", "children"),
    Input("applied-filters", "data"),
)
def update_overview(filters):
    frame = filtered_rows(filters)
    tracks = unique_tracks(frame)
    median_popularity = tracks["popularity"].median() if tracks["popularity"].notna().any() else np.nan
    cards = [
        metric_card("Track entries", f"{len(frame):,}", "Rows in the selected genre(s)"),
        metric_card("Unique tracks", f"{tracks['track_id'].nunique():,}", "Track IDs counted once"),
        metric_card("Genres", f"{frame['track_genre'].nunique():,}"),
        metric_card("Median popularity", f"{median_popularity:.0f}" if pd.notna(median_popularity) else "—", "0 to 100 scale"),
    ]
    genre_fig, popularity_fig, duration_fig = overview_figures(frame, tracks)

    stats_features = {
        "Popularity": "popularity",
        "Duration (min)": "duration_min",
        "Energy": "energy",
        "Danceability": "danceability",
    }
    rows = []
    for label, column in stats_features.items():
        values = tracks[column].dropna()
        rows.append(html.Tr([
            html.Td(label),
            html.Td(f"{values.mean():.2f}" if len(values) else "—"),
            html.Td(f"{values.median():.2f}" if len(values) else "—"),
            html.Td(f"{values.std():.2f}" if len(values) > 1 else "—"),
            html.Td(f"{values.min():.2f}" if len(values) else "—"),
            html.Td(f"{values.max():.2f}" if len(values) else "—"),
        ]))
    table = html.Table([
        html.Thead(html.Tr([html.Th(label) for label in ["Feature", "Mean", "Median", "Std. dev.", "Min", "Max"]])),
        html.Tbody(rows),
    ], className="stats-table")
    return cards, genre_fig, popularity_fig, duration_fig, table


@app.callback(
    Output("applied-genre-filters", "data"),
    Output("compare-genres", "value"),
    Output("genre-explicit", "value"),
    Output("audio-feature", "value"),
    Input("apply-genre-filter", "n_clicks"),
    Input("reset-genre-filter", "n_clicks"),
    State("compare-genres", "value"),
    State("genre-explicit", "value"),
    State("audio-feature", "value"),
    prevent_initial_call=True,
)
def update_genre_filters(_apply_clicks, _reset_clicks, selected_genres, explicit, feature):
    if callback_context.triggered_id == "reset-genre-filter":
        defaults = {"genres": DEFAULT_COMPARE_GENRES, "explicit": "All", "feature": "energy"}
        return defaults, DEFAULT_COMPARE_GENRES, "All", "energy"
    selected_genres = list(selected_genres or [])
    genres = selected_genres[:4]
    values = {"genres": genres, "explicit": explicit or "All", "feature": feature or "energy",
              "truncated": len(selected_genres) > 4}
    return values, genres, no_update, no_update


@app.callback(
    Output("genre-status", "children"),
    Output("feature-boxplot", "figure"),
    Output("energy-valence-chart", "figure"),
    Output("musical-category-chart", "figure"),
    Output("popularity-by-genre", "children"),
    Input("applied-genre-filters", "data"),
)
def update_genre_explorer(filters):
    filters = filters or {}
    selected_genres = filters.get("genres", DEFAULT_COMPARE_GENRES)[:4]
    explicit = filters.get("explicit", "All")
    feature = filters.get("feature", "energy")
    frame = DATA[DATA["track_genre"].astype(str).isin(selected_genres)].copy()
    if explicit == "Explicit":
        frame = frame[frame["explicit"]]
    elif explicit == "Non-explicit":
        frame = frame[~frame["explicit"]]

    if frame.empty:
        empty = empty_figure("Select one or more genres with matching tracks.")
        return "No tracks match the current filters.", empty, empty, empty, html.P("No results.")

    # A track can occur in multiple genres; count it once within each genre.
    by_genre = frame.drop_duplicates(["track_genre", "track_id"], keep="first")
    y_col = feature
    plot_frame = by_genre
    if feature == "duration_ms":
        plot_frame = by_genre.assign(duration_min=by_genre["duration_ms"] / 60_000)
        y_col = "duration_min"
    label = FEATURE_LABELS.get(feature, feature.replace("_", " ").title())
    box_data = plot_frame.dropna(subset=[y_col])
    if box_data.empty:
        box = empty_figure(f"{label} values are unavailable.")
    else:
        box = px.box(box_data, x="track_genre", y=y_col, color="track_genre", points=False,
                     title=f"{label} by genre", color_discrete_sequence=px.colors.qualitative.Safe)
        box.update_layout(template="plotly_white", showlegend=False, height=330,
                          xaxis_title="Genre", yaxis_title=label)

    scatter_data = by_genre.dropna(subset=["energy", "valence"])
    if scatter_data.empty:
        scatter = empty_figure("Energy and valence values are unavailable.")
    else:
        hover_cols = [c for c in ["track_name", "artists", "popularity"] if c in scatter_data.columns]
        scatter = px.scatter(scatter_data, x="energy", y="valence", color="track_genre",
                             hover_data=hover_cols, opacity=0.65,
                             title="Energy versus valence",
                             color_discrete_sequence=px.colors.qualitative.Safe)
        scatter.update_layout(template="plotly_white", height=330,
                              xaxis_title="Energy", yaxis_title="Valence")

    if "mode" in by_genre.columns and by_genre["mode"].notna().any():
        mode_counts = by_genre.dropna(subset=["mode"]).copy()
        mode_counts["Musical mode"] = mode_counts["mode"].map({0: "Minor", 1: "Major"}).fillna(mode_counts["mode"].astype(str))
        mode_counts = mode_counts.groupby("Musical mode")["track_id"].nunique().reindex(["Major", "Minor"], fill_value=0).rename("Unique tracks").reset_index()
        mode_fig = px.bar(mode_counts, x="Musical mode", y="Unique tracks", color_discrete_sequence=[GREEN],
                          title="Tracks by musical mode")
        mode_fig.update_layout(template="plotly_white", showlegend=False, height=330,
                               xaxis_title="Mode", yaxis_title="Unique tracks")
    else:
        mode_fig = empty_figure("Mode data is unavailable.")

    rows = []
    for genre, group in by_genre.groupby("track_genre"):
        pop = group["popularity"].dropna()
        rows.append({"Genre": genre.replace("_", " ").title(),
                     "Median popularity": f"{pop.median():.0f}" if len(pop) else "-",
                     "Unique tracks": f"{group['track_id'].nunique():,}"})
    popularity_table = html.Table([
        html.Thead(html.Tr([html.Th(col) for col in ["Genre", "Median popularity", "Unique tracks"]])),
        html.Tbody([html.Tr([html.Td(row[col]) for col in ["Genre", "Median popularity", "Unique tracks"]]) for row in rows]),
    ], className="stats-table")
    status = f"Showing {len(by_genre):,} genre-track entries across {by_genre['track_genre'].nunique()} selected genre(s)."
    if filters.get("truncated"):
        status += " Genre selector is limited to four comparisons."
    return status, box, scatter, mode_fig, popularity_table


register_analysis_callbacks(app)

server = app.server

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
