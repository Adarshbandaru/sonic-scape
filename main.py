from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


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

SONG_METADATA = [
    "track_name",
    "track_artist",
    "playlist_genre",
    "playlist_subgenre",
]

app = FastAPI(
    title="Sonic-Scape API",
    description="FastAPI backend for Spotify unsupervised learning analytics.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://localhost:4173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_and_scale_data() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA_URL)
    required_columns = SONG_METADATA + AUDIO_FEATURES
    df = df[required_columns].copy()

    for column in AUDIO_FEATURES:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=AUDIO_FEATURES).reset_index(drop=True)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[AUDIO_FEATURES])

    return df, scaled_features


@lru_cache(maxsize=32)
def compute_analytics(
    k: int = 5,
    tsne_sample_size: int = 3000,
    random_state: int = 42,
) -> dict[str, Any]:
    df, scaled_features = load_and_scale_data()

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(scaled_features)

    silhouette = silhouette_score(
        scaled_features,
        cluster_labels,
        sample_size=min(5000, len(df)),
        random_state=random_state,
    )

    isolation_forest = IsolationForest(
        n_estimators=250,
        contamination=0.02,
        random_state=random_state,
        n_jobs=-1,
    )
    anomaly_labels = isolation_forest.fit_predict(scaled_features)
    anomaly_count = int(np.sum(anomaly_labels == -1))

    sample_count = min(tsne_sample_size, len(df))
    rng = np.random.default_rng(random_state)
    sample_index = np.sort(rng.choice(len(df), sample_count, replace=False))
    sampled_features = scaled_features[sample_index]

    pca_coords = PCA(n_components=2, random_state=random_state).fit_transform(sampled_features)

    perplexity = min(35, max(5, sample_count // 120))
    tsne_coords = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=random_state,
    ).fit_transform(sampled_features)

    points = []
    sampled_df = df.iloc[sample_index].reset_index(drop=True)
    sampled_labels = cluster_labels[sample_index]

    for row_number, row in sampled_df.iterrows():
        points.append(
            {
                "track_name": row["track_name"],
                "track_artist": row["track_artist"],
                "playlist_genre": row["playlist_genre"],
                "playlist_subgenre": row["playlist_subgenre"],
                "cluster": int(sampled_labels[row_number]),
                "pca": {
                    "x": float(pca_coords[row_number, 0]),
                    "y": float(pca_coords[row_number, 1]),
                },
                "tsne": {
                    "x": float(tsne_coords[row_number, 0]),
                    "y": float(tsne_coords[row_number, 1]),
                },
            }
        )

    return {
        "basic_stats": {
            "total_tracks": int(len(df)),
            "features_used": AUDIO_FEATURES,
            "visualization_points": int(sample_count),
        },
        "kmeans": {
            "k": int(k),
            "inertia_wcss": float(kmeans.inertia_),
            "silhouette_score": float(silhouette),
        },
        "isolation_forest": {
            "anomalies_detected": anomaly_count,
            "contamination": 0.02,
        },
        "embeddings": {
            "points": points,
        },
    }


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "Sonic-Scape API",
        "status": "running",
        "analytics_endpoint": "/api/analytics",
    }


@app.get("/api/analytics")
def analytics(
    k: int = Query(default=5, ge=2, le=12, description="Number of k-Means clusters."),
    tsne_sample_size: int = Query(
        default=3000,
        ge=500,
        le=10000,
        description="Number of sampled points returned for PCA and t-SNE visualization.",
    ),
    random_state: int = Query(default=42, ge=0, le=9999, description="Random seed."),
) -> dict[str, Any]:
    return compute_analytics(k=k, tsne_sample_size=tsne_sample_size, random_state=random_state)
