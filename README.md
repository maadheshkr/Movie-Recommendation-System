# AI-Powered Movie Recommendation System

A production-ready Streamlit application that recommends movies using a content-based machine learning pipeline built with Pandas, NumPy, and Scikit-Learn.

## Project Structure

```text
Movie-Recommendation-System/
|-- data/
|   |-- tmdb_5000_movies.csv
|   `-- tmdb_5000_credits.csv
|-- model/
|   |-- movie_list.pkl
|   `-- similarity.pkl
|-- src/
|   |-- __init__.py
|   |-- preprocessing.py
|   |-- recommendation.py
|   `-- tmdb_api.py
|-- notebooks/
|-- assets/
|-- app.py
|-- requirements.txt
`-- README.md
```

## Features

- Content-based recommendations using movie overview, genres, keywords, cast, and director.
- TMDB 5000 Movies Dataset preprocessing with null and duplicate removal.
- CountVectorizer feature extraction with `max_features=5000` and English stop-word removal.
- Cosine similarity matrix for fast top-5 movie recommendations.
- Streamlit UI with movie dropdown, recommendation button, posters, ratings, and overviews.
- Optional TMDB API integration for posters and richer metadata.
- Persistent model artifacts saved in the `model/` directory.

## Installation

1. Clone or open this project folder.

2. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies.

```bash
pip install -r requirements.txt
```

4. Download the TMDB 5000 Movies Dataset and place these files in `data/`:

```text
data/tmdb_5000_movies.csv
data/tmdb_5000_credits.csv
```

5. Optional: set a TMDB API key for posters, ratings, and metadata.

```bash
set TMDB_API_KEY=your_api_key_here
```

6. Build the model artifacts.

```bash
python src/preprocessing.py
```

7. Run the app.

```bash
streamlit run app.py
```

## How It Works

The preprocessing pipeline loads and merges the movies and credits datasets, keeps the required fields, removes nulls and duplicates, extracts genres, keywords, the top three cast members, and the director, then combines those features into a single `tags` column.

The recommendation engine vectorizes the tags with Scikit-Learn's `CountVectorizer`, computes cosine similarity, and returns the five most similar movies for the selected title.

## Screenshots

Add screenshots of the running Streamlit app here:

```text
assets/homepage.png
assets/recommendations.png
```

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-Learn
- Requests
- TMDB API

## Future Improvements

- Add collaborative filtering using user ratings.
- Store model artifacts in cloud storage for deployment.
- Add search autocomplete and filters by genre, year, and rating.
- Add Docker support.
- Add automated tests for preprocessing and recommendation behavior.
