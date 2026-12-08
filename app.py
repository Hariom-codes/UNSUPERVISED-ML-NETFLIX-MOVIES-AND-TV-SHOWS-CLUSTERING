"""
Netflix Movies & TV Shows Clustering - Streamlit app
Run with:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

st.set_page_config(page_title="Netflix Clustering", page_icon="🎬", layout="wide")

DEFAULT_CSV = Path(__file__).parent / "NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv"


# ---------------------------------------------------------------- cached steps
@st.cache_data(show_spinner="Cleaning data...")
def load_and_clean(file_bytes_or_path):
    raw = pd.read_csv(file_bytes_or_path)
    return raw.isna().sum(), pl.clean_data(raw)


@st.cache_data(show_spinner="Building TF-IDF + SVD features...")
def make_features(df, fields, max_features, n_components):
    texts = pl.build_text(df, **fields)
    return pl.build_features(texts, max_features, n_components)


@st.cache_data(show_spinner="Scanning K values (takes ~20-40 sec)...")
def run_scan(X, k_min, k_max):
    return pl.scan_k(X, k_min, k_max)


@st.cache_data(show_spinner="Running KMeans...")
def run_kmeans(X, k):
    km = pl.fit_kmeans(X, k)
    return km, km.labels_


# ---------------------------------------------------------------- sidebar
st.sidebar.title("⚙️ Settings")
uploaded = st.sidebar.file_uploader("Upload Netflix CSV (optional)", type="csv")

st.sidebar.subheader("Text used for clustering")
fields = {
    "use_description": st.sidebar.checkbox("Description", True),
    "use_genre": st.sidebar.checkbox("Genre (listed_in)", True),
    "use_cast": st.sidebar.checkbox("Cast (first 3)", True),
    "use_director": st.sidebar.checkbox("Director", True),
    "use_country": st.sidebar.checkbox("Country", False),
}
max_features = st.sidebar.slider("TF-IDF max features", 1000, 10000, 5000, 500)
n_components = st.sidebar.slider("SVD components", 20, 200, 100, 10)
k = st.sidebar.slider("Number of clusters (K)", 2, 15, 8)

# ---------------------------------------------------------------- load data
try:
    if uploaded is not None:
        missing_counts, df = load_and_clean(uploaded)
    elif DEFAULT_CSV.exists():
        missing_counts, df = load_and_clean(DEFAULT_CSV)
    else:
        st.title("🎬 Netflix Movies & TV Shows Clustering")
        st.info("Upload the CSV from the sidebar, or place "
                f"`{DEFAULT_CSV.name}` next to app.py.")
        st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # unreadable / wrong file
    st.error(f"Could not read the file: {e}")
    st.stop()

if not any(fields.values()):
    st.warning("Select at least one text field in the sidebar.")
    st.stop()

feats = make_features(df, fields, max_features, n_components)
km, labels = run_kmeans(feats["X_red"], k)
terms = feats["tfidf"].get_feature_names_out()
cluster_terms = pl.top_terms(feats["X_tfidf"], labels, terms, n=10)
cluster_names = {c: " / ".join(t[:3]) for c, t in cluster_terms.items()}
data = df.assign(cluster=labels)
data["cluster_name"] = data["cluster"].map(cluster_names)

# ---------------------------------------------------------------- header
st.title("🎬 Netflix Movies & TV Shows Clustering")
st.caption("Unsupervised ML: TF-IDF → SVD → KMeans on descriptions, genres, cast & directors")

tab_eda, tab_k, tab_clusters, tab_rec, tab_new = st.tabs(
    ["📊 EDA", "🔍 Choose K", "🧩 Clusters", "🎯 Recommender", "✍️ Predict cluster"]
)

# ================================================================= EDA
with tab_eda:
    n_movies = int((df["type"] == "Movie").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Titles", f"{len(df):,}")
    c2.metric("Movies", f"{n_movies:,}")
    c3.metric("TV Shows", f"{len(df) - n_movies:,}")
    known = df.loc[df["primary_country"] != "Unknown", "primary_country"]
    c4.metric("Countries", known.nunique())

    left, right = st.columns(2)
    with left:
        st.subheader("Movies vs TV Shows")
        st.bar_chart(df["type"].value_counts())
        st.subheader("Top 10 countries (first listed)")
        st.bar_chart(known.value_counts().head(10))
    with right:
        st.subheader("Top 10 genres")
        genres = df["listed_in"].str.split(",").explode().str.strip()
        st.bar_chart(genres[genres != ""].value_counts().head(10))
        st.subheader("Rating distribution")
        st.bar_chart(df["rating"].value_counts())

    st.subheader("Content added to Netflix per year")
    per_year = (df.dropna(subset=["year_added"])
                  .assign(year_added=lambda d: d["year_added"].astype(int))
                  .groupby(["year_added", "type"]).size().unstack(fill_value=0))
    st.line_chart(per_year)

    with st.expander("Missing values in the raw file"):
        st.dataframe(missing_counts.rename("missing").to_frame())

# ================================================================= CHOOSE K
with tab_k:
    st.markdown(
        "**Elbow method**: look for where the inertia curve bends. "
        "**Silhouette score**: higher = better separated clusters (max 1). "
        "Text clusters usually score low (0.02-0.10) because words overlap a lot - that's normal."
    )
    c1, c2 = st.columns(2)
    k_min = c1.number_input("Min K", 2, 10, 2)
    k_max = c2.number_input("Max K", 3, 20, 12)
    if k_max <= k_min:
        st.warning("Max K must be bigger than Min K.")
    elif st.button("Run K scan"):
        st.session_state["scan"] = run_scan(feats["X_red"], int(k_min), int(k_max))

    if "scan" in st.session_state:
        scan = st.session_state["scan"]
        a, b = st.columns(2)
        a.subheader("Elbow (inertia)")
        a.line_chart(scan.set_index("k")["inertia"])
        b.subheader("Silhouette score")
        b.line_chart(scan.set_index("k")["silhouette"])
        best = scan.loc[scan["silhouette"].idxmax()]
        st.success(f"Best silhouette at K = {int(best['k'])} "
                   f"(score {best['silhouette']:.3f}). Set K in the sidebar.")
        st.dataframe(scan.round(4))
    st.caption(f"SVD keeps {feats['explained_variance']:.1%} of the information "
               f"from the TF-IDF matrix.")

# ================================================================= CLUSTERS
with tab_clusters:
    sizes = data.groupby("cluster").agg(
        size=("title", "size"),
        movie_share=("type", lambda s: round((s == "Movie").mean() * 100, 1)),
    )
    sizes["name (top words)"] = sizes.index.map(cluster_names)
    sizes["top 10 words"] = sizes.index.map(lambda c: ", ".join(cluster_terms[c]))
    st.subheader(f"{k} clusters found")
    st.dataframe(sizes.rename(columns={"movie_share": "movie %"}))
    st.bar_chart(sizes["size"])

    st.subheader("Cluster map (2-D view)")
    coords = pl.project_2d(feats["X_red"])
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab20", s=6, alpha=0.7)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(*sc.legend_elements(), title="cluster", loc="best", fontsize=7)
    st.pyplot(fig)
    st.caption("Overlap here is expected: 100 dimensions are squeezed into 2.")

    st.subheader("Browse a cluster")
    pick = st.selectbox("Cluster", sorted(cluster_names),
                        format_func=lambda c: f"{c} - {cluster_names[c]}")
    type_filter = st.radio("Type", ["All", "Movie", "TV Show"], horizontal=True)
    view = data[data["cluster"] == pick]
    if type_filter != "All":
        view = view[view["type"] == type_filter]
    st.write(f"{len(view)} titles")
    st.dataframe(view[["title", "type", "listed_in", "release_year", "description"]]
                 .head(100), hide_index=True)

# ================================================================= RECOMMENDER
with tab_rec:
    st.subheader("Find similar titles")
    title = st.selectbox("Pick a title", sorted(df["title"].unique()))
    n_rec = st.slider("How many?", 3, 20, 10)
    same = st.checkbox("Only from the same cluster", False)
    if st.button("Recommend"):
        recs = pl.recommend(data, feats["X_red"], title, n_rec, labels, same)
        st.write(f"**{title}** is in cluster "
                 f"**{int(data.loc[data['title'] == title, 'cluster'].iloc[0])}**")
        if recs.empty:
            st.info("No other titles found with these filters.")
        else:
            st.dataframe(recs, hide_index=True)

# ================================================================= NEW TEXT
with tab_new:
    st.subheader("Which cluster does a new plot belong to?")
    text = st.text_area("Paste a description", height=120,
                        placeholder="A group of friends go on a road trip to find a lost pet...")
    genres_in = st.text_input(
        "Genres (optional, comma separated)", placeholder="Kids' TV, TV Comedies",
        help="Clusters are mostly genre-driven. Adding genres gives a much better prediction.")
    if st.button("Predict cluster"):
        try:
            g = genres_in if fields["use_genre"] else ""
            c, similar = pl.predict_new(text, feats, km, data, genres=g)
            st.success(f"Cluster {c}: {cluster_names[c]}")
            st.write("Most similar titles:")
            st.dataframe(similar, hide_index=True)
        except ValueError as e:
            st.warning(str(e))
