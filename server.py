import os, json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify

from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix

app = Flask(__name__, static_folder="frontend", static_url_path="")

ART = joblib.load(os.path.join("models", "artifacts.joblib"))
TFIDF = ART["tfidf"]
TFIDF_MAT = ART["tfidf_matrix"]
MOVIES = ART["movies"].reset_index(drop=True)
UIM = ART["uim"]  # users x movies
USER_ID_TO_IDX = ART["user_id_to_idx"]
MOVIE_ID_TO_IDX = ART["movie_id_to_idx"]
IDX_TO_MOVIE_ID = {v: k for k, v in MOVIE_ID_TO_IDX.items()}

@app.route("/")
def index():
    return app.send_static_file("index.html")

@app.route("/titles")
def titles():
    # Return a compact list of titles with their movieId
    out = MOVIES[["movieId", "title", "genres"]].to_dict(orient="records")
    return jsonify(out)

@app.route("/recommend_by_title")
def recommend_by_title():
    title = request.args.get("title")
    n = int(request.args.get("n", 10))
    if not title:
        return jsonify({"error": "title is required"}), 400

    # Find the first movie that matches title exactly (case-insensitive)
    matches = MOVIES[MOVIES["title"].str.lower() == title.lower()]
    if matches.empty:
        return jsonify({"error": f"title '{title}' not found"}), 404
    idx = matches.index[0]

    sim = cosine_similarity(TFIDF_MAT[idx], TFIDF_MAT).flatten()
    # Exclude itself
    sim[idx] = -1.0
    top_idx = sim.argsort()[::-1][:n]
    recs = []
    for i in top_idx:
        recs.append({
            "title": str(MOVIES.loc[i, "title"]),
            "genres": str(MOVIES.loc[i, "genres"]),
            "similarity": float(sim[i])
        })
    return jsonify({"based_on": str(MOVIES.loc[idx, "title"]), "recommendations": recs})

@app.route("/recommend_for_user")
def recommend_for_user():
    try:
        user_id = int(request.args.get("userId", ""))
    except ValueError:
        return jsonify({"error": "userId must be an integer"}), 400
    n = int(request.args.get("n", 10))

    if user_id not in USER_ID_TO_IDX:
        return jsonify({"error": f"userId {user_id} not found"}), 404
    uidx = USER_ID_TO_IDX[user_id]
    user_row = UIM.getrow(uidx)  # 1 x M

    # Indices of items the user has rated
    rated_items = user_row.indices
    if rated_items.size == 0:
        return jsonify({"error": f"userId {user_id} has no ratings"}), 404

    # Compute similarity between ALL items and items the user rated
    # (M x M_rated) sparse matrix
    from sklearn.metrics.pairwise import cosine_similarity
    sim_all_vs_rated = cosine_similarity(UIM.T, UIM.T[:, rated_items])

    # Weighted sum of similarities by user's ratings
    rated_scores = user_row.data  # ratings aligned with rated_items
    scores = sim_all_vs_rated.dot(rated_scores)

    # Zero out items already rated
    scores[rated_items] = -np.inf

    top_idx = np.argpartition(-scores, min(n, len(scores)-1))[:n]
    # Sort those top by score
    top_idx = top_idx[np.argsort(-scores[top_idx])]

    out = []
    for i in top_idx:
        mid = IDX_TO_MOVIE_ID[i]
        row = MOVIES[MOVIES["movieId"] == mid].iloc[0]
        out.append({
            "title": str(row["title"]),
            "genres": str(row["genres"]),
            "score": float(scores[i])
        })
    return jsonify({"userId": user_id, "recommendations": out})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
