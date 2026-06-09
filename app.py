"""Streamlit app for the AI-powered movie recommendation system."""

from __future__ import annotations

from html import escape

import streamlit as st

from src.recommendation import get_theme_options, recommend_by_theme


st.set_page_config(
    page_title="AI Movie Recommender",
    page_icon="movie",
    layout="wide",
)


def inject_styles() -> None:
    """Add a compact, modern visual layer to the Streamlit interface."""
    st.markdown(
        """
        <style>
            :root {
                --app-bg: #0f1218;
                --panel-bg: #171b24;
                --panel-border: #2b3140;
                --text-main: #f5f7fb;
                --text-muted: #b8c0cf;
                --accent: #ff4b5c;
            }
            .stApp {
                background: var(--app-bg);
                color: var(--text-main);
            }
            .main {
                background: var(--app-bg);
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 3rem;
            }
            .app-title {
                font-size: 2.5rem;
                font-weight: 800;
                color: var(--text-main);
                margin-bottom: 0.25rem;
                letter-spacing: 0;
            }
            .app-subtitle {
                color: var(--text-muted);
                font-size: 1rem;
                margin-bottom: 1.5rem;
            }
            h1, h2, h3, label, .stMarkdown, .stSelectbox label {
                color: var(--text-main) !important;
            }
            div[data-baseweb="select"] > div {
                background: #242936;
                border-color: #343a49;
                color: var(--text-main);
            }
            .stButton > button {
                background: var(--accent);
                color: #ffffff;
                border: 0;
                border-radius: 8px;
                font-weight: 700;
            }
            .stButton > button:hover {
                background: #ff6372;
                color: #ffffff;
                border: 0;
            }
            .movie-card {
                min-height: 210px;
                border: 1px solid var(--panel-border);
                border-radius: 8px;
                background: var(--panel-bg);
                padding: 1rem;
                box-shadow: 0 14px 34px rgba(0, 0, 0, 0.22);
            }
            .movie-card h3 {
                font-size: 1.25rem;
                margin: 0 0 0.5rem 0;
                color: var(--text-main);
                line-height: 1.3;
                letter-spacing: 0;
            }
            .movie-card p {
                color: var(--text-muted);
                font-size: 0.88rem;
                line-height: 1.35;
                margin: 0;
            }
            .metric-line {
                font-size: 0.86rem;
                color: #ffb4bd;
                margin-bottom: 0.55rem;
                font-weight: 700;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def cached_themes() -> list[str]:
    """Cache available genre and theme choices for the dropdown."""
    return get_theme_options()


@st.cache_data(show_spinner=False)
def cached_recommendations(theme_name: str):
    """Cache recommendations for repeated theme selections."""
    return recommend_by_theme(theme_name)


def render_movie_card(movie: dict) -> None:
    """Render a single text-only recommendation card."""
    title = escape(movie["title"])
    overview = movie.get("overview") or "Overview not available."
    overview = escape(overview)
    score = movie.get("similarity_score", 0)

    short_overview = f"{overview[:260]}{'...' if len(overview) > 260 else ''}"
    st.markdown(
        f"""
        <div class="movie-card">
            <h3>{title}</h3>
            <div class="metric-line">Match score: {score}</div>
            <p>{short_overview}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit application."""
    inject_styles()

    st.markdown('<div class="app-title">AI-Powered Movie Recommendation System</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Pick a genre or theme and get movie ideas with short details.</div>',
        unsafe_allow_html=True,
    )

    try:
        themes = cached_themes()
    except Exception as exc:
        st.error(str(exc))
        st.info(
            "Add `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` to the `data/` folder, "
            "then run `python src/preprocessing.py` or restart this app."
        )
        return

    selected_theme = st.selectbox("Choose a genre or theme", themes, index=0)
    recommend_clicked = st.button("Recommend", type="primary", use_container_width=False)

    if recommend_clicked:
        with st.spinner("Finding similar movies..."):
            recommendations = cached_recommendations(selected_theme)

        if not recommendations:
            st.warning("No recommendations found for the selected movie.")
            return

        st.subheader("Recommended Movies")
        columns = st.columns(2)
        for index, movie in enumerate(recommendations):
            column = columns[index % 2]
            with column:
                render_movie_card(movie)


if __name__ == "__main__":
    main()
