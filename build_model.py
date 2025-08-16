import os, io, zipfile, requests, pandas as pd, numpy as np, joblib

DATA_DIR = "data"
MODELS_DIR = "models"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(DATA_DIR)

def build_models():
    root = None
    # Find the extracted folder
    for name in os.listdir(DATA_DIR):
        p = os.path.join(DATA_DIR, name)
        if os.path.isdir(p) and name.startswith("ml-latest-small"):
            root = p
            break
    if not root:
        raise RuntimeError("Extracted dataset folder not found.")

    movies = pd.read_csv(os.path.join(root, "movies.csv"))
    ratings = pd.read_csv(os.path.join(root, "ratings.csv"))
    # Prepare content-based TF-IDF on genres (pipe '|' -> space)
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    movies["genres_str"] = movies["genres"].fillna("").str.replace("|", " ", regex=False)
    tfidf = TfidfVectorizer(token_pattern=r"[^ ]+")
    tfidf_matrix = tfidf.fit_transform(movies["genres_str"])

    # Build user-item matrix (for item-based CF)
    from scipy.sparse import csr_matrix
    user_ids = ratings["userId"].unique()
    movie_ids = movies["movieId"].unique()
    user_id_to_idx = {uid: i for i, uid in enumerate(sorted(user_ids))}
    movie_id_to_idx = {mid: i for i, mid in enumerate(sorted(movie_ids))}

    rows = ratings["userId"].map(user_id_to_idx)
    cols = ratings["movieId"].map(movie_id_to_idx)
    data = ratings["rating"].astype(np.float32)
    uim = csr_matrix((data, (rows, cols)), shape=(len(user_id_to_idx), len(movie_id_to_idx)))

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump({
        "tfidf": tfidf,
        "tfidf_matrix": tfidf_matrix,
        "movies": movies,
        "user_id_to_idx": user_id_to_idx,
        "movie_id_to_idx": movie_id_to_idx,
        "uim": uim
    }, os.path.join(MODELS_DIR, "artifacts.joblib"))

def main():
    print("Downloading MovieLens (ml-latest-small)...")
    download_and_extract()
    print("Building models...")
    build_models()
    print("Done. Artifacts saved to models/.")

if __name__ == "__main__":
    main()
