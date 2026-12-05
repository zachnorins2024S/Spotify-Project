"""Frontend views for backend analysis exports.

Expected CSV exports live in the ``analysis`` folder. Until they are available,
the views show a clear connection message instead of inventing results.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, dcc, html

ANALYSIS_DIR = Path(__file__).resolve().parent / "analysis"
GREEN = "#18845B"
MUTED = "#657780"


def read_export(filename):
    path = ANALYSIS_DIR / filename
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError):
        return None


def empty_figure(message):
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font={"size": 14, "color": MUTED})
    fig.update_layout(template="plotly_white", height=320,
                      margin=dict(l=25, r=20, t=45, b=35))
    return fig


def _find_col(df, candidates):
    lower = {str(col).lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _table(df, max_rows=20):
    if df is None or df.empty:
        return html.P("No backend export is available yet.", className="empty-note")
    shown = df.head(max_rows)
    return html.Div(html.Table([
        html.Thead(html.Tr([html.Th(str(c).replace("_", " ").title()) for c in shown.columns])),
        html.Tbody([html.Tr([html.Td("-" if pd.isna(v) else str(v)) for v in row])
                    for row in shown.itertuples(index=False, name=None)]),
    ], className="stats-table"), className="table-scroll")


def _result_card(label, value):
    return html.Div([html.Div(label, className="metric-label"),
                     html.Div(value, className="metric-value")], className="metric-card")


def build_analysis_layout(features):
    feature_options = [{"label": x.replace("_", " ").title(), "value": x} for x in features]
    initial_feature = features[0] if features else "energy"
    return html.Div([
        html.Div([
            html.H2("Analysis results"),
            html.P("This area will display the model and data-quality exports produced by the backend."),
        ], className="page-heading"),
        dcc.Tabs(id="results-subtabs", value="models", className="subtabs", children=[
            dcc.Tab(label="Models", value="models", children=[
                html.Div(id="model-status", className="data-status"),
                html.Div(id="model-metrics", className="metric-grid"),
                html.Div([
                    html.Div(dcc.Graph(id="confusion-chart", config={"displayModeBar": False}), className="chart-card"),
                    html.Div(dcc.Graph(id="cluster-chart", config={"displayModeBar": False}), className="chart-card"),
                ], className="chart-grid two-up"),
                html.Div([
                    html.Div([
                        html.H3("Explicit-content permutation test"),
                        html.Div(id="permutation-summary", className="result-callout"),
                    ], className="stats-card"),
                    html.Div(dcc.Graph(id="permutation-chart", config={"displayModeBar": False}), className="chart-card"),
                ], className="chart-grid two-up"),
            ]),
            dcc.Tab(label="Projections", value="projections", children=[
                html.Div([
                    html.Div([
                        html.Label("Projection"),
                        dcc.Dropdown(id="projection-kind", options=[
                            {"label": "PCA", "value": "pca"}, {"label": "LDA", "value": "lda"}
                        ], value="pca", clearable=False),
                    ], className="filter-field"),
                    html.Div([
                        html.Label("Color by"),
                        dcc.Dropdown(id="projection-color", options=[
                            {"label": "Genre group", "value": "genre_group"},
                            {"label": "Original genre", "value": "track_genre"},
                            {"label": "Cluster", "value": "cluster"},
                        ], value="track_genre", clearable=False),
                    ], className="filter-field"),
                ], className="filter-bar compact-filter"),
                html.Div(id="projection-status", className="data-status"),
                html.Div([
                    html.Div(dcc.Graph(id="projection-chart", config={"displayModeBar": False}), className="chart-card"),
                    html.Div(dcc.Graph(id="scree-chart", config={"displayModeBar": False}), className="chart-card"),
                ], className="chart-grid two-up"),
            ]),
            dcc.Tab(label="Data quality", value="quality", children=[
                html.Div([
                    html.Div([
                        html.Label("Inspect"),
                        dcc.Dropdown(id="quality-view", options=[
                            {"label": "Outliers", "value": "outliers"},
                            {"label": "Normality", "value": "normality"},
                        ], value="outliers", clearable=False),
                    ], className="filter-field"),
                    html.Div([
                        html.Label("Feature"),
                        dcc.Dropdown(id="quality-feature", options=feature_options,
                                     value=initial_feature, clearable=False),
                    ], className="filter-field"),
                    html.Div([
                        html.Label("Data view"),
                        dcc.Dropdown(id="quality-stage", options=[
                            {"label": "Before cleaning", "value": "before"},
                            {"label": "After cleaning", "value": "after"},
                        ], value="after", clearable=False),
                    ], className="filter-field"),
                ], className="filter-bar compact-filter"),
                html.Div(id="quality-status", className="data-status"),
                html.Div(dcc.Graph(id="quality-chart", config={"displayModeBar": False}), className="chart-card"),
                html.Div([
                    html.H3(id="quality-table-title"),
                    html.Div(id="quality-table"),
                ], className="stats-card"),
            ]),
        ]),
    ], className="analysis-content")


def register_analysis_callbacks(app):
    @app.callback(
        Output("model-status", "children"),
        Output("model-metrics", "children"),
        Output("confusion-chart", "figure"),
        Output("cluster-chart", "figure"),
        Output("permutation-summary", "children"),
        Output("permutation-chart", "figure"),
        Input("results-subtabs", "value"),
    )
    def show_models(_active_tab):
        metrics = read_export("model_metrics.csv")
        if metrics is None or metrics.empty:
            status = "Waiting for backend exports. Add model_metrics.csv, confusion_matrix.csv, " \
                     "cluster_assignments.csv, and permutation outputs under analysis/."
            cards = [_result_card("Accuracy", "-"), _result_card("Macro-F1", "-"),
                     _result_card("Baseline accuracy", "-")]
        else:
            row = metrics.iloc[0]
            cards = [_result_card("Accuracy", _fmt(row.get("accuracy"))),
                     _result_card("Macro-F1", _fmt(row.get("macro_f1"))),
                     _result_card("Baseline accuracy", _fmt(row.get("baseline_accuracy")))]
            status = "Model metrics use the held-out evaluation split."

        matrix = read_export("confusion_matrix.csv")
        confusion = _confusion_figure(matrix)
        clusters = read_export("cluster_assignments.csv")
        cluster_fig = _cluster_figure(clusters)
        perm_summary = read_export("permutation_summary.csv")
        perm_dist = read_export("permutation_distribution.csv")
        if perm_summary is None or perm_summary.empty:
            summary = "Permutation-test summary will appear here when the backend export is ready."
        else:
            row = perm_summary.iloc[0]
            diff = _fmt(row.get("observed_difference"))
            pval = _fmt(row.get("p_value"))
            summary = f"Observed mean popularity difference: {diff}  |  p-value: {pval}"
        return status, cards, confusion, cluster_fig, summary, _permutation_figure(perm_dist)

    @app.callback(
        Output("projection-status", "children"),
        Output("projection-chart", "figure"),
        Output("scree-chart", "figure"),
        Input("projection-kind", "value"),
        Input("projection-color", "value"),
    )
    def show_projection(kind, color_column):
        name = "pca_projection.csv" if kind == "pca" else "lda_projection.csv"
        frame = read_export(name)
        projection = _projection_figure(frame, color_column, kind)
        if frame is None:
            status = f"Waiting for analysis/{name}. Expected columns: component_1, component_2, and a genre label."
        else:
            status = "Projection points are precomputed by the backend; these controls only change the display."
        variance = read_export("pca_variance.csv") if kind == "pca" else None
        scree = _scree_figure(variance) if kind == "pca" else empty_figure("Scree plot applies to PCA only.")
        return status, projection, scree

    @app.callback(
        Output("quality-status", "children"),
        Output("quality-chart", "figure"),
        Output("quality-table-title", "children"),
        Output("quality-table", "children"),
        Input("quality-view", "value"),
        Input("quality-feature", "value"),
        Input("quality-stage", "value"),
    )
    def show_quality(view, feature, stage):
        if view == "outliers":
            frame = read_export("outlier_flags.csv")
            if frame is None:
                return ("Waiting for analysis/outlier_flags.csv. Expected columns include feature, outlier_score, "
                        "flagged, track_name, and track_genre.",
                        empty_figure("Outlier review will appear when the backend export is ready."),
                        "Flagged tracks", html.P("No outlier export is available yet.", className="empty-note"))
            feature_col = _find_col(frame, ["feature"])
            if feature_col:
                frame = frame[frame[feature_col].astype(str) == str(feature)]
            value_col = _find_col(frame, [f"value_{stage}", "value", feature])
            score_col = _find_col(frame, ["outlier_score", "score"])
            if value_col and score_col and not frame.empty:
                flag_col = _find_col(frame, ["flagged", "is_outlier", "flag"])
                fig = px.scatter(frame, x=value_col, y=score_col,
                                 color=flag_col if flag_col else None,
                                 hover_data=[c for c in ["track_name", "track_genre", "track_id"] if c in frame.columns],
                                 title=f"{feature.replace('_', ' ').title()} outlier review",
                                 color_discrete_sequence=["#9AA9AF", GREEN])
                fig.update_layout(template="plotly_white", height=320, xaxis_title=feature, yaxis_title="Outlier score")
            else:
                fig = empty_figure("Outlier export is missing a value or score column for this selection.")
            flag_col = _find_col(frame, ["flagged", "is_outlier", "flag"])
            flagged = frame[frame[flag_col].astype(str).str.lower().isin(["true", "1", "yes", "flagged"])] if flag_col else frame
            return ("Flags prompt review; the dashboard does not remove rows automatically.", fig,
                    "Flagged tracks", _table(flagged))

        tests = read_export("normality_tests.csv")
        points = read_export("normality_qq_points.csv")
        if tests is None:
            table = html.P("No normality-test export is available yet.", className="empty-note")
            status = "Waiting for analysis/normality_tests.csv and analysis/normality_qq_points.csv."
        else:
            feature_col = _find_col(tests, ["feature"])
            stage_col = _find_col(tests, ["stage", "data_view"])
            if feature_col:
                tests = tests[tests[feature_col].astype(str) == str(feature)]
            if stage_col:
                tests = tests[tests[stage_col].astype(str).str.lower().str.startswith(stage)]
            table = _table(tests)
            status = "Normality tests and Q-Q points are supplied by the backend."
        qfig = _qq_figure(points, feature, stage)
        return status, qfig, "Normality tests", table


def _fmt(value):
    try:
        if pd.isna(value):
            return "-"
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _confusion_figure(frame):
    if frame is None or frame.empty:
        return empty_figure("Waiting for confusion_matrix.csv")
    actual = _find_col(frame, ["actual", "actual_class", "true_label"])
    predicted = _find_col(frame, ["predicted", "predicted_class"])
    count = _find_col(frame, ["count", "n", "value"])
    if actual and predicted and count:
        matrix = frame.pivot_table(index=actual, columns=predicted, values=count, aggfunc="sum", fill_value=0)
        z = matrix.values
        xlabels, ylabels = matrix.columns.astype(str), matrix.index.astype(str)
    else:
        label_col = actual or frame.columns[0]
        wide = frame.set_index(label_col)
        z = wide.select_dtypes(include="number").values
        xlabels, ylabels = wide.select_dtypes(include="number").columns.astype(str), wide.index.astype(str)
    if z.size == 0:
        return empty_figure("Confusion matrix export has no usable counts.")
    fig = go.Figure(go.Heatmap(z=z, x=xlabels, y=ylabels, colorscale="Greens", text=z, texttemplate="%{text}"))
    fig.update_layout(template="plotly_white", title="Popularity classification", xaxis_title="Predicted class",
                      yaxis_title="Actual class", height=320, margin=dict(l=40, r=20, t=48, b=40))
    return fig


def _cluster_figure(frame):
    if frame is None or frame.empty:
        return empty_figure("Waiting for cluster_assignments.csv")
    x = _find_col(frame, ["pc1", "component_1", "x"])
    y = _find_col(frame, ["pc2", "component_2", "y"])
    group = _find_col(frame, ["cluster", "cluster_label"])
    if not x or not y:
        return empty_figure("Cluster export needs PC1 and PC2 coordinates.")
    fig = px.scatter(frame, x=x, y=y, color=group, hover_data=[c for c in ["track_name", "track_genre", "track_id"] if c in frame.columns],
                     title="Audio feature clusters", color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(template="plotly_white", height=320, xaxis_title="PC1", yaxis_title="PC2")
    return fig


def _permutation_figure(frame):
    if frame is None or frame.empty:
        return empty_figure("Waiting for permutation_distribution.csv")
    col = _find_col(frame, ["difference", "mean_difference", "statistic"])
    if not col:
        return empty_figure("Permutation export needs a difference column.")
    fig = px.histogram(frame, x=col, nbins=30, color_discrete_sequence=["#708B9B"], title="Shuffled-label distribution")
    fig.update_layout(template="plotly_white", xaxis_title="Mean popularity difference", yaxis_title="Permutations", height=320)
    return fig


def _projection_figure(frame, color_column, kind):
    if frame is None or frame.empty:
        name = "pca_projection.csv" if kind == "pca" else "lda_projection.csv"
        return empty_figure(f"Waiting for {name}")
    x = _find_col(frame, ["component_1", "pc1", "lda1", "x"])
    y = _find_col(frame, ["component_2", "pc2", "lda2", "y"])
    if not x or not y:
        return empty_figure("Projection export needs component_1 and component_2.")
    color = _find_col(frame, [color_column, "genre_group", "track_genre", "cluster"])
    fig = px.scatter(frame, x=x, y=y, color=color, opacity=0.72,
                     hover_data=[c for c in ["track_name", "track_genre", "track_id"] if c in frame.columns],
                     title=f"{kind.upper()} track projection", color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_layout(template="plotly_white", height=390, xaxis_title=x.replace("_", " ").title(), yaxis_title=y.replace("_", " ").title())
    return fig


def _scree_figure(frame):
    if frame is None or frame.empty:
        return empty_figure("Waiting for pca_variance.csv")
    comp = _find_col(frame, ["component", "principal_component"])
    variance = _find_col(frame, ["explained_variance_ratio", "variance_explained", "explained_variance"])
    if not comp or not variance:
        return empty_figure("PCA variance export needs component and explained_variance_ratio columns.")
    fig = px.bar(frame, x=comp, y=variance, color_discrete_sequence=[GREEN], title="PCA explained variance")
    fig.update_layout(template="plotly_white", height=390, xaxis_title="Principal component", yaxis_title="Variance explained")
    return fig


def _qq_figure(points, feature, stage):
    if points is not None and not points.empty:
        feature_col = _find_col(points, ["feature"])
        stage_col = _find_col(points, ["stage", "data_view"])
        x = _find_col(points, ["theoretical_quantile", "theoretical"])
        y = _find_col(points, ["observed_quantile", "observed"])
        if feature_col:
            points = points[points[feature_col].astype(str) == str(feature)]
        if stage_col:
            points = points[points[stage_col].astype(str).str.lower().str.startswith(stage)]
        if x and y and not points.empty:
            fig = px.scatter(points, x=x, y=y, color_discrete_sequence=[GREEN], title=f"Q-Q plot: {feature}")
            low = min(points[x].min(), points[y].min())
            high = max(points[x].max(), points[y].max())
            fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Reference line"))
            fig.update_layout(template="plotly_white", height=320, xaxis_title="Theoretical quantiles", yaxis_title="Observed quantiles")
            return fig
    return empty_figure("Waiting for Q-Q point export for this feature and stage.")
