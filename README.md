# Netflix Movies & TV Shows Clustering

Unsupervised ML project that groups 7,787 Netflix titles into 10 clusters using only their content (description, genre, cast, director).

**Live app:** # Netflix Movies & TV Shows Clustering

Unsupervised ML project that groups 7,787 Netflix titles into 10 clusters using only their content (description, genre, cast, director).

**Live app:** https://unsupervised-ml-netflix-movies-and-tv-shows-clustering-m5m3tpn.streamlit.app/

## What it does
- EDA of the Netflix catalogue
- Picks K using elbow and silhouette score
- Shows clusters with their top words
- Recommends similar titles (cosine similarity)
- Predicts the cluster of a new description

## Method
TF-IDF -> Truncated SVD (100 components) -> Normalizer -> KMeans (K=10).
Compared with Agglomerative clustering and DBSCAN. KMeans scored best
(silhouette 0.135, Davies-Bouldin 2.54, Calinski-Harabasz 344).

## Files
- `Netflix_Clustering_Unsupervised_ML.ipynb` - full analysis
- `app.py`, `pipeline.py` - Streamlit app
- `NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv` - dataset

## Run locally
pip install -r requirements.txt
streamlit run app.py

## What it does
- EDA of the Netflix catalogue
- Picks K using elbow and silhouette score
- Shows clusters with their top words
- Recommends similar titles (cosine similarity)
- Predicts the cluster of a new description

## Method
TF-IDF -> Truncated SVD (100 components) -> Normalizer -> KMeans (K=10).
Compared with Agglomerative clustering and DBSCAN. KMeans scored best
(silhouette 0.135, Davies-Bouldin 2.54, Calinski-Harabasz 344).

## Files
- `Netflix_Clustering_Unsupervised_ML.ipynb` - full analysis
- `app.py`, `pipeline.py` - Streamlit app
- `NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv` - dataset

## Run locally
pip install -r requirements.txt
streamlit run app.py
