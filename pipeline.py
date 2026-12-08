"""
pipeline.py - all the ML / data logic for the Netflix clustering app.

Keeping this separate from app.py means:
  * app.py only handles the UI (buttons, charts, layout)
  * this file can be tested / reused without Streamlit
"""
import re

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer

REQUIRED_COLUMNS = [
    "show_id", "type", "title", "director", "cast", "country",
    "date_added", "release_year", "rating", "duration", "listed_in", "description",
]

# sklearn already ships an English stop-word list, so no nltk download needed.
# A few extra words appear once apostrophes are removed ("don't" -> "dont").
EXTRA_STOP_WORDS = {
    "dont", "doesnt", "didnt", "cant", "wont", "isnt", "arent", "wasnt",
    "hes", "shes", "theyre", "youre", "ive", "ill", "thats", "lets",
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS


# --------------------------------------------------------------------------
# 1. DATA CLEANING
# --------------------------------------------------------------------------
def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Return an analysis-ready copy of the raw Netflix dataframe."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = raw.copy()

    # Missing text fields -> 'Unknown' (these stay as rows; we do NOT drop them)
    for col in ["director", "cast", "country", "rating"]:
        df[col] = df[col].fillna("Unknown")
    for col in ["description", "listed_in"]:
        df[col] = df[col].fillna("")

    # Dates: the column has leading spaces (" August 4, 2017"), so strip first
    df["date_added"] = pd.to_datetime(
        df["date_added"].astype(str).str.strip(), errors="coerce"
    )
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month

    # '93 min' -> 93.0 ; '4 Seasons' -> 4.0
    df["duration_num"] = pd.to_numeric(
        df["duration"].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )

    # First listed country only (e.g. 'India, United States' -> 'India')
    df["primary_country"] = df["country"].str.split(",").str[0].str.strip()

    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. TEXT PREPARATION
# --------------------------------------------------------------------------
def clean_text(text) -> str:
    """lowercase -> drop apostrophes -> keep letters only -> remove stop words."""
    text = str(text).lower()
    text = re.sub(r"'s\b", "", text)       # "man's" -> "man"
    text = text.replace("'", "")           # "don't" -> "dont"
    text = re.sub(r"[^a-z\s]", " ", text)  # drop digits / punctuation
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]
    return " ".join(words)


def _names_to_tokens(value, limit=None) -> str:
    """'Kevin Hart, Ice Cube' -> 'kevinhart icecube'  (each name = ONE token)."""
    if not isinstance(value, str) or value.strip() in ("", "Unknown"):
        return ""
    parts = value.split(",")
    if limit:
        parts = parts[:limit]
    tokens = []
    for p in parts:
        t = re.sub(r"[^a-z]", "", p.lower())
        if t:
            tokens.append(t)
    return " ".join(tokens)


def build_text(df, use_description=True, use_genre=True, use_cast=True,
               use_director=True, use_country=False) -> pd.Series:
    """Combine the chosen columns into one text string per title."""
    parts = []
    if use_description:
        parts.append(df["description"].apply(clean_text))
    if use_genre:
        g = df["listed_in"].apply(_names_to_tokens)
        parts.append(g + " " + g)  # repeated => genre gets extra weight
    if use_cast:
        parts.append(df["cast"].apply(lambda v: _names_to_tokens(v, limit=3)))
    if use_director:
        parts.append(df["director"].apply(_names_to_tokens))
    if use_country:
        parts.append(df["primary_country"].apply(_names_to_tokens))
    if not parts:
        raise ValueError("Select at least one text field.")

    text = parts[0]
    for p in parts[1:]:
        text = text + " " + p
    return text.str.split().str.join(" ")  # collapse extra spaces


# --------------------------------------------------------------------------
# 3. FEATURES: TF-IDF -> SVD -> Normalizer
# --------------------------------------------------------------------------
def build_features(texts: pd.Series, max_features=5000, n_components=100) -> dict:
    tfidf = TfidfVectorizer(
        max_features=max_features, min_df=2, max_df=0.5, sublinear_tf=True
    )
    X_tfidf = tfidf.fit_transform(texts)

    n_comp = max(2, min(n_components, X_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    normalizer = Normalizer(copy=False)
    X_red = normalizer.fit_transform(svd.fit_transform(X_tfidf))

    return {
        "tfidf": tfidf,
        "svd": svd,
        "normalizer": normalizer,
        "X_tfidf": X_tfidf,
        "X_red": X_red,
        "explained_variance": float(svd.explained_variance_ratio_.sum()),
    }


# --------------------------------------------------------------------------
# 4. CLUSTERING
# --------------------------------------------------------------------------
def scan_k(X, k_min=2, k_max=12) -> pd.DataFrame:
    """Try many K values; record inertia (elbow) and silhouette score."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=5, random_state=42).fit(X)
        sil = silhouette_score(
            X, km.labels_, sample_size=min(3000, len(X)), random_state=42
        )
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil})
    return pd.DataFrame(rows)


def fit_kmeans(X, k):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    return km


def top_terms(X_tfidf, labels, terms, n=10) -> dict:
    """For each cluster: the n words with highest average TF-IDF weight."""
    out = {}
    for c in np.unique(labels):
        mean_vec = np.asarray(X_tfidf[labels == c].mean(axis=0)).ravel()
        idx = mean_vec.argsort()[::-1][:n]
        out[int(c)] = [terms[i] for i in idx]
    return out


def project_2d(X) -> np.ndarray:
    """Squash the 100-dim vectors to 2-D just for plotting."""
    return PCA(n_components=2, random_state=42).fit_transform(X)


# --------------------------------------------------------------------------
# 5. RECOMMENDER + PREDICT NEW TEXT
# --------------------------------------------------------------------------
def recommend(df, X_red, title, n=10, labels=None, same_cluster=False):
    """Top-n most similar titles (cosine similarity; vectors are unit length)."""
    matches = df.index[df["title"].str.lower() == title.lower()]
    if len(matches) == 0:
        raise ValueError(f"Title not found: {title}")
    i = matches[0]

    sims = X_red @ X_red[i]
    sims[i] = -1  # never recommend itself
    if same_cluster and labels is not None:
        sims = np.where(labels == labels[i], sims, -1)

    order = np.argsort(sims)[::-1][:n]
    order = [j for j in order if sims[j] > -1]
    result = df.loc[order, ["title", "type", "listed_in", "release_year"]].copy()
    result["similarity"] = sims[order].round(3)
    if labels is not None:
        result["cluster"] = labels[order]
    return result


def predict_new(text, feats, kmeans, df, n=5, genres=""):
    """Put a brand-new description through the SAME pipeline and find its cluster.

    Clusters are genre-driven (genre tokens were part of the training text),
    so pass `genres` (comma separated, e.g. "Kids' TV, TV Comedies") when known.
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Description has no usable words after cleaning.")
    g = _names_to_tokens(genres)
    if g:
        cleaned = f"{cleaned} {g} {g}"
    vec = feats["tfidf"].transform([cleaned])
    red = feats["normalizer"].transform(feats["svd"].transform(vec))
    cluster = int(kmeans.predict(red)[0])

    sims = feats["X_red"] @ red[0]
    order = np.argsort(sims)[::-1][:n]
    similar = df.loc[order, ["title", "type", "listed_in"]].copy()
    similar["similarity"] = sims[order].round(3)
    return cluster, similar
