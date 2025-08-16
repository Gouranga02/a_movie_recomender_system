# Movie Recommendation System — Flask + HTML

We build two techniques:
1. **Content-based** (using TF-IDF on genres) — "show me movies similar to *this* movie".
2. **Item-based collaborative filtering (CF)** — "recommend movies for a **user** based on what they liked".

We use the **MovieLens ml-latest-small** dataset (~100k ratings, ~9k movies).

## 1) Requirements
- Python 3.9+
- Recommended: create a virtual environment

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## 2) Download data + build models
```bash
python build_model.py
```
This will download MovieLens **ml-latest-small** to `data/`, build the content-based vectorizer and the user–item matrix for CF, and save them to `models/`.

## 3) Run the web app
```bash
python server.py
```
Open your browser at: http://localhost:5000

- Use the dropdown to pick a movie and get **similar** movies (content-based).
- Or enter a **User ID** from the dataset (e.g., 1–610) to get CF recommendations.

## 4) Project structure
```
movie_recommender_system/
├─ data/                         # downloaded dataset (created by build_model.py)
├─ models/                       # saved vectorizer + matrices
├─ frontend/
│  ├─ index.html
│  ├─ script.js
│  └─ style.css
├─ build_model.py                # downloads data and builds artifacts
├─ server.py                     # Flask API + static frontend
└─ requirements.txt
```

## 5) Notes
- The dataset’s **User IDs** are 1..610. If you enter an ID not in the data, you’ll get a friendly message.
- CF uses item–item cosine similarity computed on the fly (efficient for this dataset size).
- Start with **5–10** recommendations and adjust.
