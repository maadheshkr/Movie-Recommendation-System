"""TMDB API helpers for posters and movie metadata."""

from __future__ import annotations

import os
from typing import Any

import requests


TMDB_BASE_URL = "https://api.themoviedb.org/3"
POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='500' height='750' "
    "viewBox='0 0 500 750'%3E%3Crect width='500' height='750' fill='%231b1d27'/%3E"
    "%3Crect x='36' y='36' width='428' height='678' rx='18' fill='%23262a36' "
    "stroke='%233b4050'/%3E%3Ctext x='250' y='360' text-anchor='middle' "
    "font-family='Arial,sans-serif' font-size='34' font-weight='700' fill='%23f5f7fb'%3ENo Poster%3C/text%3E"
    "%3Ctext x='250' y='405' text-anchor='middle' font-family='Arial,sans-serif' "
    "font-size='20' fill='%23aeb6c7'%3ETMDB API key needed%3C/text%3E%3C/svg%3E"
)


def _api_key() -> str | None:
    """Read the TMDB API key from environment variables."""
    return os.getenv("TMDB_API_KEY") or os.getenv("TMDB_API_TOKEN")


def _get_json(endpoint: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call TMDB and return JSON, or an empty dictionary on failure."""
    api_key = _api_key()
    if not api_key:
        return {}

    request_params = {"api_key": api_key, **(params or {})}
    try:
        response = requests.get(f"{TMDB_BASE_URL}{endpoint}", params=request_params, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return {}


def fetch_movie_metadata(movie_id: int) -> dict[str, Any]:
    """Fetch title, rating, overview, runtime, and release date for a TMDB movie."""
    data = _get_json(f"/movie/{movie_id}")
    if not data:
        return {}

    return {
        "title": data.get("title"),
        "rating": data.get("vote_average"),
        "overview": data.get("overview"),
        "runtime": data.get("runtime"),
        "release_date": data.get("release_date"),
    }


def fetch_poster(movie_id: int) -> str:
    """Return a full poster URL for a TMDB movie ID."""
    data = _get_json(f"/movie/{movie_id}")
    poster_path = data.get("poster_path")
    return f"{POSTER_BASE_URL}{poster_path}" if poster_path else PLACEHOLDER_POSTER


def fetch_rating(movie_id: int) -> float | None:
    """Return the TMDB vote average when available."""
    metadata = fetch_movie_metadata(movie_id)
    rating = metadata.get("rating")
    return float(rating) if rating is not None else None
