from io import StringIO
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-01-21/spotify_songs.csv"

PREFERRED_AUDIO_FEATURES = [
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

PREFERRED_METADATA = [
    "track_name",
    "track_artist",
    "playlist_genre",
    "playlist_subgenre",
]

MAX_FEATURES = 12
DATASET_STATE: dict[str, Any] = {
    "df": None,
    "name": "Spotify Songs 2020",
    "source": "default",
}
ANALYTICS_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


app = FastAPI(
    title="Sonic-Scape API",
    description="FastAPI backend for configurable unsupervised audio analytics.",
    version="2.0.0",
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


def invalidate_cache() -> None:
    ANALYTICS_CACHE.clear()


def coerce_numeric_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric_df = df.copy()
    for column in numeric_df.columns:
        numeric_df[column] = pd.to_numeric(numeric_df[column], errors="ignore")

    numeric_columns = numeric_df.select_dtypes(include=[np.number]).columns.tolist()
    preferred = [column for column in PREFERRED_AUDIO_FEATURES if column in numeric_columns]
    if len(preferred) >= 2:
        selected_features = preferred
    else:
        selected_features = numeric_columns[:MAX_FEATURES]

    if len(selected_features) < 2:
        raise HTTPException(
            status_code=400,
            detail="Dataset must contain at least two numeric columns for clustering.",
        )

    cleaned = df.copy()
    for column in selected_features:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=selected_features).reset_index(drop=True)
    if len(cleaned) < 10:
        raise HTTPException(
            status_code=400,
            detail="Dataset must contain at least 10 valid rows after numeric cleaning.",
        )

    return cleaned, selected_features


def get_metadata_value(row: pd.Series, fallback_index: int) -> dict[str, str]:
    title = row.get("track_name", row.get("name", row.get("title", f"Row {fallback_index + 1}")))
    artist = row.get("track_artist", row.get("artist", row.get("author", "Unknown")))
    genre = row.get("playlist_genre", row.get("genre", row.get("category", "Uploaded data")))
    subgenre = row.get("playlist_subgenre", row.get("subgenre", row.get("type", "numeric profile")))
    return {
        "track_name": str(title),
        "track_artist": str(artist),
        "playlist_genre": str(genre),
        "playlist_subgenre": str(subgenre),
    }


def default_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_URL)


def active_dataset() -> pd.DataFrame:
    if DATASET_STATE["df"] is None:
        DATASET_STATE["df"] = default_dataset()
    return DATASET_STATE["df"].copy()


def safe_records(df: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    preview = df.head(limit).replace({np.nan: None})
    return preview.to_dict(orient="records")


def compute_analytics(
    k: int = 5,
    tsne_sample_size: int = 3000,
    random_state: int = 42,
    contamination: float = 0.02,
) -> dict[str, Any]:
    cache_key = (
        DATASET_STATE["name"],
        DATASET_STATE["source"],
        id(DATASET_STATE["df"]),
        k,
        tsne_sample_size,
        random_state,
        contamination,
    )
    if cache_key in ANALYTICS_CACHE:
        return ANALYTICS_CACHE[cache_key]

    raw_df = active_dataset()
    df, features = coerce_numeric_features(raw_df)
    k = min(k, len(df) - 1)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features])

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
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    anomaly_labels = isolation_forest.fit_predict(scaled_features)
    anomaly_scores = isolation_forest.decision_function(scaled_features)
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
        metadata = get_metadata_value(row, int(sample_index[row_number]))
        points.append(
            {
                **metadata,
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

    scored_df = df.copy()
    scored_df["cluster"] = cluster_labels
    scored_df["anomaly_score"] = anomaly_scores
    scored_df["is_anomaly"] = anomaly_labels == -1
    anomaly_rows = scored_df.sort_values("anomaly_score").head(12)

    feature_summary = (
        df[features]
        .describe()
        .loc[["mean", "std", "min", "max"]]
        .round(3)
        .replace({np.nan: None})
        .to_dict()
    )

    cluster_sizes = (
        pd.Series(cluster_labels)
        .value_counts()
        .sort_index()
        .rename_axis("cluster")
        .reset_index(name="count")
        .to_dict(orient="records")
    )

    response = {
        "dataset": {
            "name": DATASET_STATE["name"],
            "source": DATASET_STATE["source"],
            "rows_before_cleaning": int(len(raw_df)),
            "rows_after_cleaning": int(len(df)),
            "columns": raw_df.columns.tolist(),
        },
        "basic_stats": {
            "total_tracks": int(len(df)),
            "features_used": features,
            "visualization_points": int(sample_count),
        },
        "kmeans": {
            "k": int(k),
            "inertia_wcss": float(kmeans.inertia_),
            "silhouette_score": float(silhouette),
            "cluster_sizes": cluster_sizes,
        },
        "isolation_forest": {
            "anomalies_detected": anomaly_count,
            "contamination": float(contamination),
        },
        "embeddings": {
            "points": points,
        },
        "tables": {
            "preview": safe_records(df, limit=12),
            "top_anomalies": safe_records(anomaly_rows, limit=12),
            "feature_summary": feature_summary,
        },
    }
    ANALYTICS_CACHE[cache_key] = response
    return response


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": "Sonic-Scape API",
        "status": "running",
        "analytics_endpoint": "/api/analytics",
        "upload_endpoint": "/api/dataset/upload",
    }


@app.get("/api/dataset/status")
def dataset_status() -> dict[str, Any]:
    df = active_dataset()
    cleaned, features = coerce_numeric_features(df)
    return {
        "name": DATASET_STATE["name"],
        "source": DATASET_STATE["source"],
        "rows": int(len(cleaned)),
        "columns": df.columns.tolist(),
        "features_used": features,
    }


@app.post("/api/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a CSV file.")

    content = await file.read()
    try:
        text = content.decode("utf-8-sig")
        uploaded_df = pd.read_csv(StringIO(text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    cleaned_df, features = coerce_numeric_features(uploaded_df)
    DATASET_STATE["df"] = uploaded_df
    DATASET_STATE["name"] = file.filename
    DATASET_STATE["source"] = "uploaded"
    invalidate_cache()

    return {
        "message": "Dataset uploaded successfully.",
        "name": file.filename,
        "rows_before_cleaning": int(len(uploaded_df)),
        "rows_after_cleaning": int(len(cleaned_df)),
        "features_used": features,
    }


@app.post("/api/dataset/reset")
def reset_dataset() -> dict[str, str]:
    DATASET_STATE["df"] = default_dataset()
    DATASET_STATE["name"] = "Spotify Songs 2020"
    DATASET_STATE["source"] = "default"
    invalidate_cache()
    return {"message": "Dataset reset to default Spotify data."}


@app.get("/api/analytics")
def analytics(
    k: int = Query(default=5, ge=2, le=12, description="Number of k-Means clusters."),
    tsne_sample_size: int = Query(
        default=3000,
        ge=10,
        le=10000,
        description="Number of sampled points returned for PCA and t-SNE visualization.",
    ),
    random_state: int = Query(default=42, ge=0, le=9999, description="Random seed."),
    contamination: float = Query(default=0.02, ge=0.005, le=0.1, description="Isolation Forest contamination."),
) -> dict[str, Any]:
    return compute_analytics(
        k=k,
        tsne_sample_size=tsne_sample_size,
        random_state=random_state,
        contamination=contamination,
    )
