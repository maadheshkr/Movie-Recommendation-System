"""Recommendation utilities backed by precomputed content similarity."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessing import MOVIE_LIST_PATH, SIMILARITY_PATH, create_artifacts


THEME_QUERIES = {
    "Action": "action fight battle hero mission chase adventure explosion martialarts",
    "Adventure": "adventure journey quest island treasure expedition fantasy",
    "Animation": "animation animated family cartoon children",
    "Comedy": "comedy funny humor hilarious friendship family romance",
    "Crime": "crime gangster police detective murder investigation heist",
    "Drama": "drama emotional life family relationship tragedy personal",
    "Fantasy": "fantasy magic magical kingdom supernatural adventure",
    "Horror": "horror scary ghost demon haunted killer monster supernatural fear",
    "Mystery": "mystery detective secret investigation murder hidden truth",
    "Romance": "romance love romantic relationship couple marriage heartbreak",
    "Science Fiction": "sciencefiction space alien future robot technology dystopian",
    "Thriller": "thriller suspense danger conspiracy survival crime intense",
    "War": "war soldier army battle military worldwar combat",
}


def load_artifacts(auto_create: bool = True) -> tuple[pd.DataFrame, Any]:
    """Load model artifacts, optionally generating them from CSV data first."""
    if auto_create and (not MOVIE_LIST_PATH.exists() or not SIMILARITY_PATH.exists()):
        create_artifacts()

    if not MOVIE_LIST_PATH.exists() or not SIMILARITY_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts were not found. Run `python src/preprocessing.py` after adding the TMDB CSV files."
        )

    with Path(MOVIE_LIST_PATH).open("rb") as file:
        movies = pickle.load(file)

    with Path(SIMILARITY_PATH).open("rb") as file:
        similarity = pickle.load(file)

    return movies, similarity


def get_movie_titles() -> list[str]:
    """Return all available movie titles for UI dropdowns."""
    movies, _ = load_artifacts()
    return sorted(movies["title"].tolist())


def get_theme_options() -> list[str]:
    """Return supported genre and theme choices for the Streamlit app."""
    return list(THEME_QUERIES.keys())


def _overview_text(overview: Any) -> str:
    """Convert stored overview data into readable text."""
    return " ".join(overview) if isinstance(overview, list) else str(overview)


def recommend_by_theme(theme_name: str, top_n: int = 10) -> list[dict[str, Any]]:
    """Return movies that best match a selected genre or theme."""
    movies, _ = load_artifacts()
    query = THEME_QUERIES.get(theme_name, theme_name).lower()

    # Fit a small vector space using movie tags plus the selected theme query.
    vectorizer = CountVectorizer(max_features=5000, stop_words="english")
    vectors = vectorizer.fit_transform([*movies["tags"].tolist(), query])
    scores = cosine_similarity(vectors[-1], vectors[:-1]).flatten()

    top_indices = scores.argsort()[::-1][:top_n]
    recommendations: list[dict[str, Any]] = []
    for index in top_indices:
        if scores[index] <= 0:
            continue

        movie = movies.iloc[index]
        recommendations.append(
            {
                "movie_id": int(movie["movie_id"]),
                "title": movie["title"],
                "overview": _overview_text(movie["overview"]),
                "similarity_score": round(float(scores[index]), 3),
            }
        )

    return recommendations


def recommend(movie_name: str) -> list[dict[str, Any]]:
    """Return the top 5 content-based recommendations for a movie title."""
    movies, similarity = load_artifacts()

    matches = movies[movies["title"].str.lower() == movie_name.lower()]
    if matches.empty:
        return []

    movie_index = matches.index[0]
    distances = list(enumerate(similarity[movie_index]))
    recommended_indices = sorted(distances, key=lambda item: item[1], reverse=True)[1:6]

    recommendations: list[dict[str, Any]] = []
    for index, score in recommended_indices:
        movie = movies.iloc[index]
        recommendations.append(
            {
                "movie_id": int(movie["movie_id"]),
                "title": movie["title"],
                "overview": _overview_text(movie["overview"]),
                "similarity_score": round(float(score), 3),
            }
        )

    return recommendations
