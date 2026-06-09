"""Data preparation and model artifact generation for movie recommendations."""

from __future__ import annotations

import ast
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

MOVIES_CSV = DATA_DIR / "tmdb_5000_movies.csv"
CREDITS_CSV = DATA_DIR / "tmdb_5000_credits.csv"
MOVIE_LIST_PATH = MODEL_DIR / "movie_list.pkl"
SIMILARITY_PATH = MODEL_DIR / "similarity.pkl"


def _parse_json_like(value: Any) -> list[dict[str, Any]]:
    """Safely parse TMDB columns stored as stringified Python lists."""
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []

    return parsed if isinstance(parsed, list) else []


def extract_names(value: Any) -> list[str]:
    """Extract genre or keyword names from TMDB structured columns."""
    return [item.get("name", "") for item in _parse_json_like(value) if item.get("name")]


def extract_top_cast(value: Any, limit: int = 3) -> list[str]:
    """Extract the top-billed cast members used for content matching."""
    cast = _parse_json_like(value)
    return [item.get("name", "") for item in cast[:limit] if item.get("name")]


def extract_director(value: Any) -> list[str]:
    """Extract the director from the crew list."""
    crew = _parse_json_like(value)
    return [item.get("name", "") for item in crew if item.get("job") == "Director" and item.get("name")]


def _normalize_token(token: str) -> str:
    """Remove spaces so multi-word entities are treated as single signals."""
    return re.sub(r"\s+", "", token.lower())


def _normalize_tokens(tokens: list[str]) -> list[str]:
    return [_normalize_token(token) for token in tokens if token]


def _normalize_overview(overview: str) -> list[str]:
    """Convert an overview paragraph into normalized word tokens."""
    return str(overview).lower().split()


def load_raw_data(
    movies_path: Path = MOVIES_CSV,
    credits_path: Path = CREDITS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the TMDB movies and credits CSV files."""
    missing_files = [path for path in (movies_path, credits_path) if not path.exists()]
    if missing_files:
        missing = ", ".join(str(path) for path in missing_files)
        raise FileNotFoundError(
            f"Missing dataset file(s): {missing}. Place the TMDB 5000 CSV files in the data folder."
        )

    return pd.read_csv(movies_path), pd.read_csv(credits_path)


def preprocess_data(
    movies_df: pd.DataFrame,
    credits_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge, clean, and transform TMDB data into model-ready movie records."""
    merged = movies_df.merge(credits_df, on="title")

    required_columns = ["movie_id", "title", "genres", "keywords", "overview", "cast", "crew"]
    missing_columns = [column for column in required_columns if column not in merged.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required column(s): {', '.join(missing_columns)}")

    movies = merged[required_columns].copy()

    # Remove records that cannot support useful recommendations.
    movies.dropna(inplace=True)
    movies.drop_duplicates(subset=["movie_id", "title"], inplace=True)

    # Extract important semantic signals from the nested TMDB columns.
    movies["genres"] = movies["genres"].apply(extract_names).apply(_normalize_tokens)
    movies["keywords"] = movies["keywords"].apply(extract_names).apply(_normalize_tokens)
    movies["cast"] = movies["cast"].apply(extract_top_cast).apply(_normalize_tokens)
    movies["crew"] = movies["crew"].apply(extract_director).apply(_normalize_tokens)
    movies["overview"] = movies["overview"].apply(_normalize_overview)

    # Combine all textual features into a single bag-of-words input.
    movies["tags"] = (
        movies["overview"]
        + movies["genres"]
        + movies["keywords"]
        + movies["cast"]
        + movies["crew"]
    )
    movies["tags"] = movies["tags"].apply(lambda tokens: " ".join(tokens))

    return movies[["movie_id", "title", "overview", "tags"]].reset_index(drop=True)


def build_similarity_matrix(movies: pd.DataFrame) -> np.ndarray:
    """Create a count-vectorized cosine similarity matrix."""
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform(movies["tags"]).toarray()
    return cosine_similarity(vectors)


def save_artifacts(movies: pd.DataFrame, similarity) -> None:
    """Persist processed movies and their similarity matrix."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with MOVIE_LIST_PATH.open("wb") as file:
        pickle.dump(movies, file)

    with SIMILARITY_PATH.open("wb") as file:
        pickle.dump(similarity, file)


def create_artifacts() -> tuple[pd.DataFrame, Any]:
    """Run the full preprocessing pipeline and save model artifacts."""
    movies_df, credits_df = load_raw_data()
    processed_movies = preprocess_data(movies_df, credits_df)
    similarity = build_similarity_matrix(processed_movies)
    save_artifacts(processed_movies, similarity)
    return processed_movies, similarity


if __name__ == "__main__":
    create_artifacts()
    print(f"Saved processed data to {MOVIE_LIST_PATH}")
    print(f"Saved similarity matrix to {SIMILARITY_PATH}")
