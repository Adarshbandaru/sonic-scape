import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


APP_TITLE = "Sonic-Scape"
APP_SUBTITLE = "Spotify Audio Analytics"
DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv"

AUDIO_FEATURES = [
    "track_popularity",
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

SONG_COLUMNS = [
    "track_name",
    "track_artist",
    "track_album_name",
    "playlist_genre",
    "playlist_subgenre",
]

PLOT_COLORS = [
    "#00E5FF",
    "#FF4D8D",
    "#7CFF6B",
    "#FFD166",
    "#B388FF",
    "#FF8A4C",
    "#5EEAD4",
    "#F472B6",
    "#A3E635",
    "#60A5FA",
    "#FACC15",
    "#FB7185",
]


st.set_page_config(
    page_title=f"{APP_TITLE}: {APP_SUBTITLE}",
    page_icon="music",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #070A12;
            --panel: rgba(15, 23, 42, 0.74);
            --panel-strong: rgba(15, 23, 42, 0.92);
            --line: rgba(148, 163, 184, 0.20);
            --text: #F8FAFC;
            --muted: #CBD5E1;
            --cyan: #00E5FF;
            --pink: #FF4D8D;
            --green: #7CFF6B;
        }

        .stApp {
            background:
                radial-gradient(circle at 18% 16%, rgba(0, 229, 255, 0.15), transparent 28%),
                radial-gradient(circle at 80% 8%, rgba(255, 77, 141, 0.14), transparent 24%),
                linear-gradient(135deg, #070A12 0%, #111827 48%, #10131F 100%);
            color: var(--text);
        }

        section[data-testid="stSidebar"] {
            background: rgba(2, 6, 23, 0.94);
            border-right: 1px solid var(--line);
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] label {
            color: var(--text);
        }

        div[data-testid="stSidebarContent"] {
            padding-top: 1.4rem;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        .hero {
            min-height: 260px;
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            padding: 2rem;
            background:
                linear-gradient(100deg, rgba(7, 10, 18, 0.92), rgba(7, 10, 18, 0.62)),
                repeating-linear-gradient(90deg,
                    rgba(0, 229, 255, 0.18) 0px,
                    rgba(0, 229, 255, 0.18) 2px,
                    transparent 2px,
                    transparent 18px),
                linear-gradient(135deg, rgba(0, 229, 255, 0.22), rgba(255, 77, 141, 0.18));
            box-shadow: 0 24px 70px rgba(0, 0, 0, 0.26);
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            margin-bottom: 1.35rem;
        }

        .eyebrow {
            color: var(--green);
            font-size: 0.82rem;
            text-transform: uppercase;
            font-weight: 800;
            letter-spacing: 0.12rem;
            margin-bottom: 0.45rem;
        }

        .hero h1 {
            color: var(--text);
            font-size: clamp(2.4rem, 5vw, 5rem);
            line-height: 0.94;
            margin: 0;
            letter-spacing: 0;
        }

        .hero p {
            color: var(--muted);
            max-width: 820px;
            margin: 0.85rem 0 0;
            font-size: 1.05rem;
        }

        .section-title {
            margin-top: 1.55rem;
            margin-bottom: 0.25rem;
            color: var(--text);
            font-size: 1.35rem;
            font-weight: 800;
        }

        .section-copy {
            color: var(--muted);
            font-size: 0.98rem;
            margin-bottom: 0.85rem;
        }

        .insight {
            border: 1px solid var(--line);
            background: var(--panel);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            min-height: 118px;
        }

        .insight .label {
            color: var(--muted);
            font-size: 0.84rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06rem;
        }

        .insight .value {
            color: var(--text);
            font-size: 1.55rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }

        .insight .note {
            color: var(--muted);
            font-size: 0.86rem;
            margin-top: 0.35rem;
        }

        div[data-testid="stMetric"] {
            background: var(--panel-strong);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            min-height: 118px;
        }

        div[data-testid="stMetricLabel"] p {
            color: var(--muted);
            font-weight: 700;
        }

        div[data-testid="stMetricValue"] {
            color: var(--text);
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            overflow: hidden;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.35rem;
        }

        .stTabs [data-baseweb="tab"] {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid var(--line);
            border-radius: 8px;
            color: var(--muted);
            padding: 0.6rem 0.9rem;
        }

        .stTabs [aria-selected="true"] {
            color: var(--text);
            border-color: rgba(0, 229, 255, 0.55);
        }

        a {
            color: var(--cyan) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner="Streaming Spotify tracks from the public dataset...")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL)
    selected_cols = list(dict.fromkeys(SONG_COLUMNS + AUDIO_FEATURES))
    df = df[selected_cols].copy()

    for column in AUDIO_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=selected_cols).drop_duplicates().reset_index(drop=True)
    return df


@st.cache_data(show_spinner="Standardizing audio features...")
def standardize_features(df: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(df[AUDIO_FEATURES])


@st.cache_data(show_spinner="Training k-Means clustering model...")
def cluster_tracks(scaled_features: np.ndarray, n_clusters: int, random_state: int) -> tuple[np.ndarray, float]:
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = model.fit_predict(scaled_features)
    return labels, float(model.inertia_)


@st.cache_data(show_spinner="Scoring unusual tracks with Isolation Forest...")
def detect_anomalies(scaled_features: np.ndarray, contamination: float, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(scaled_features)
    return model.decision_function(scaled_features), model.predict(scaled_features)


@st.cache_data(show_spinner="Projecting the sound space into 2D...")
def make_embeddings(
    scaled_features: np.ndarray,
    sample_size: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_rows = scaled_features.shape[0]
    sampled_n = min(sample_size, n_rows)
    rng = np.random.default_rng(random_state)
    sample_index = np.sort(rng.choice(n_rows, sampled_n, replace=False))

    pca_all = PCA(n_components=2, random_state=random_state).fit_transform(scaled_features)
    pca_sample = pca_all[sample_index]

    perplexity = min(35, max(5, sampled_n // 120))
    tsne_sample = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    ).fit_transform(scaled_features[sample_index])

    return sample_index, pca_sample, tsne_sample


def plot_embedding(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str,
) -> px.scatter:
    fig = px.scatter(
        data,
        x=x,
        y=y,
        color="cluster",
        hover_name="track_name",
        hover_data={
            "track_artist": True,
            "playlist_genre": True,
            "track_popularity": True,
            "danceability": ":.2f",
            "energy": ":.2f",
            "valence": ":.2f",
            "cluster": True,
            x: False,
            y: False,
        },
        color_discrete_sequence=PLOT_COLORS,
        template="plotly_dark",
        title=title,
        opacity=0.76,
    )
    fig.update_traces(marker={"size": 6, "line": {"width": 0}})
    fig.update_layout(
        height=620,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(2,6,23,0.45)",
        legend_title_text="Cluster",
        margin={"l": 16, "r": 16, "t": 56, "b": 18},
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#F8FAFC"},
        title={"font": {"size": 18}},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.14)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.14)", zeroline=False)
    return fig


def feature_radar(cluster_profile: pd.DataFrame) -> px.line_polar:
    long_profile = cluster_profile.reset_index().melt(
        id_vars="cluster",
        value_vars=AUDIO_FEATURES,
        var_name="feature",
        value_name="mean_z_score",
    )
    fig = px.line_polar(
        long_profile,
        r="mean_z_score",
        theta="feature",
        color="cluster",
        line_close=True,
        color_discrete_sequence=PLOT_COLORS,
        template="plotly_dark",
        title="Cluster Audio Signatures",
    )
    fig.update_traces(fill="toself", opacity=0.72)
    fig.update_layout(
        height=540,
        paper_bgcolor="rgba(0,0,0,0)",
        polar_bgcolor="rgba(2,6,23,0.45)",
        margin={"l": 18, "r": 18, "t": 58, "b": 18},
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#F8FAFC"},
        legend_title_text="Cluster",
    )
    return fig


def top_cluster_traits(cluster_profile: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster, values in cluster_profile.iterrows():
        strongest = values.abs().sort_values(ascending=False).head(3).index.tolist()
        traits = []
        for feature in strongest:
            direction = "high" if values[feature] > 0 else "low"
            traits.append(f"{direction} {feature}")
        rows.append({"cluster": cluster, "signature": ", ".join(traits)})
    return pd.DataFrame(rows)


inject_css()
start_time = time.perf_counter()
df = load_data()
scaled_features = standardize_features(df)

with st.sidebar:
    st.title("Sonic-Scape")
    st.caption("Zero-touch unsupervised Spotify analytics")

    st.divider()
    n_clusters = st.slider("k-Means clusters", 2, 12, 5, 1)
    contamination = st.slider("Anomaly rate", 0.005, 0.080, 0.020, 0.005, format="%.3f")
    tsne_sample_size = st.slider("t-SNE sample size", 1000, 10000, 5000, 1000)
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)

    st.divider()
    selected_genres = st.multiselect(
        "Filter dashboard by genre",
        options=sorted(df["playlist_genre"].unique()),
        placeholder="All genres",
    )

labels, inertia = cluster_tracks(scaled_features, n_clusters, random_state)
anomaly_scores, anomaly_flags = detect_anomalies(scaled_features, contamination, random_state)
sample_index, pca_sample, tsne_sample = make_embeddings(scaled_features, tsne_sample_size, random_state)
elapsed = time.perf_counter() - start_time

model_df = df.copy()
model_df["cluster"] = labels.astype(str)
model_df["anomaly_score"] = anomaly_scores
model_df["is_anomaly"] = anomaly_flags == -1

silhouette = silhouette_score(
    scaled_features,
    labels,
    sample_size=min(6000, len(model_df)),
    random_state=random_state,
)

viz_df = model_df.iloc[sample_index].copy()
viz_df["pca_1"] = pca_sample[:, 0]
viz_df["pca_2"] = pca_sample[:, 1]
viz_df["tsne_1"] = tsne_sample[:, 0]
viz_df["tsne_2"] = tsne_sample[:, 1]

if selected_genres:
    viz_df = viz_df[viz_df["playlist_genre"].isin(selected_genres)]

with st.sidebar:
    st.divider()
    st.caption(f"Loaded {len(model_df):,} clean tracks")
    st.caption(f"Pipeline refresh: {elapsed:.1f}s")
    st.link_button("Dataset source", DATA_URL)

st.markdown(
    f"""
    <section class="hero">
        <div class="eyebrow">Unsupervised learning dashboard</div>
        <h1>{APP_TITLE}</h1>
        <p>
            {APP_SUBTITLE} clusters Spotify tracks by rhythm, energy, mood, acoustic texture,
            and popularity, then surfaces outlier tracks that break the usual sonic patterns.
        </p>
    </section>
    """,
    unsafe_allow_html=True,
)

metric_1, metric_2, metric_3, metric_4 = st.columns(4)
metric_1.metric("Clean Tracks", f"{len(model_df):,}")
metric_2.metric("Inertia / WCSS", f"{inertia:,.0f}")
metric_3.metric("Silhouette Score", f"{silhouette:.3f}")
metric_4.metric("Anomalies Found", f"{int(model_df['is_anomaly'].sum()):,}")

st.markdown(
    """
    <div class="section-title">Dimensionality Reduction Dashboard</div>
    <div class="section-copy">
        PCA shows the broad linear structure of the feature space. t-SNE focuses on local
        neighborhoods, making it easier to spot pockets of similar songs. Both views use the
        same k-Means cluster labels.
    </div>
    """,
    unsafe_allow_html=True,
)

plot_left, plot_right = st.columns(2)
with plot_left:
    st.plotly_chart(
        plot_embedding(viz_df, "pca_1", "pca_2", "2D PCA Cluster Map"),
        use_container_width=True,
    )
with plot_right:
    st.plotly_chart(
        plot_embedding(viz_df, "tsne_1", "tsne_2", "2D t-SNE Cluster Map"),
        use_container_width=True,
    )

tabs = st.tabs(["Cluster Intelligence", "Anomaly Radar", "Data Explorer"])

with tabs[0]:
    st.markdown(
        """
        <div class="section-title">Cluster Intelligence</div>
        <div class="section-copy">
            Standardized averages reveal the personality of each sonic cluster. Positive values
            are above the dataset average; negative values are below it.
        </div>
        """,
        unsafe_allow_html=True,
    )

    scaled_df = pd.DataFrame(scaled_features, columns=AUDIO_FEATURES)
    cluster_profile = (
        scaled_df.assign(cluster=model_df["cluster"].values)
        .groupby("cluster")[AUDIO_FEATURES]
        .mean()
        .round(2)
    )

    radar_col, table_col = st.columns([1.15, 0.85])
    with radar_col:
        st.plotly_chart(feature_radar(cluster_profile), use_container_width=True)
    with table_col:
        st.dataframe(
            top_cluster_traits(cluster_profile),
            use_container_width=True,
            hide_index=True,
        )
        st.dataframe(
            cluster_profile,
            use_container_width=True,
        )

with tabs[1]:
    st.markdown(
        """
        <div class="section-title">Top 10 Most Anomalous Tracks</div>
        <div class="section-copy">
            Isolation Forest identifies tracks with rare combinations of popularity, tempo,
            rhythm, intensity, mood, and acoustic properties. Lower scores are stranger.
        </div>
        """,
        unsafe_allow_html=True,
    )

    anomaly_table = (
        model_df.sort_values("anomaly_score", ascending=True)
        .head(10)
        [
            [
                "track_name",
                "track_artist",
                "track_album_name",
                "playlist_genre",
                "playlist_subgenre",
                "track_popularity",
                "danceability",
                "energy",
                "valence",
                "tempo",
                "cluster",
                "anomaly_score",
            ]
        ]
        .reset_index(drop=True)
    )
    st.dataframe(anomaly_table, use_container_width=True, hide_index=True)

    anomaly_plot_df = model_df.nsmallest(30, "anomaly_score").copy()
    fig = px.bar(
        anomaly_plot_df.sort_values("anomaly_score", ascending=True),
        x="anomaly_score",
        y="track_name",
        color="cluster",
        hover_data=["track_artist", "playlist_genre", "track_popularity", "tempo"],
        orientation="h",
        title="Thirty Strangest Tracks by Isolation Forest Score",
        color_discrete_sequence=PLOT_COLORS,
        template="plotly_dark",
    )
    fig.update_layout(
        height=720,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(2,6,23,0.45)",
        margin={"l": 16, "r": 16, "t": 58, "b": 18},
        yaxis={"categoryorder": "total ascending"},
    )
    st.plotly_chart(fig, use_container_width=True)

with tabs[2]:
    st.markdown(
        """
        <div class="section-title">Data Explorer</div>
        <div class="section-copy">
            Search the cleaned dataset after preprocessing and model scoring. This keeps the
            workflow transparent from raw public URL to final unsupervised-learning outputs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    search = st.text_input("Search by song, artist, album, genre, or subgenre")
    explorer_df = model_df.copy()
    if selected_genres:
        explorer_df = explorer_df[explorer_df["playlist_genre"].isin(selected_genres)]
    if search:
        query = search.strip().lower()
        mask = pd.Series(False, index=explorer_df.index)
        for column in SONG_COLUMNS:
            mask = mask | explorer_df[column].str.lower().str.contains(query, regex=False)
        explorer_df = explorer_df[mask]

    st.dataframe(
        explorer_df[
            SONG_COLUMNS
            + [
                "track_popularity",
                "danceability",
                "energy",
                "loudness",
                "speechiness",
                "acousticness",
                "instrumentalness",
                "liveness",
                "valence",
                "tempo",
                "cluster",
                "anomaly_score",
                "is_anomaly",
            ]
        ].head(1000),
        use_container_width=True,
        hide_index=True,
    )

st.caption(
    "Built with pandas, scikit-learn, Plotly, and Streamlit. Data loads directly from the public raw GitHub URL."
)
