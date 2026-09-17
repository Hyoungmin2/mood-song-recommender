# Mood Song Recommender

A personal project that recommends similar songs from a natural-language
sentence about mood, weather, or walking pace, or from a song title you
already like. It's built on Kaggle's [Spotify Tracks
Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
(roughly 110k tracks with audio features and genre labels).

The final deliverable is a Streamlit web app (`app.py`), built on top of a
content-based recommendation engine, a natural-language context parser, and
a like/skip feedback collection feature.

## Key Features

- **Song-based recommendation**: Enter a song title and get the 10 most
  similar songs based on audio features (danceability, energy, valence,
  tempo, etc.) and genre.
- **Context-text-based recommendation**: Enter a free-form sentence like
  "rainy and calm" or "upbeat, going for a jog," and the app reads the
  mood, weather, or walking pace from that sentence to recommend a
  matching song. If you also enter a preferred artist, it searches within
  that artist's genre and pins the best-matching song by that artist as
  the #1 result.
- **Semantic sentence understanding**: The context-text parser above uses
  not only a predefined keyword dictionary (rule-based matching), but also
  a Korean sentence-embedding model (`jhgan/ko-sroberta-multitask`) to
  match expressions that aren't in the dictionary (e.g., "gloomy because
  of the monsoon rain") to semantically similar keywords (optional
  feature — see installation instructions below).
- **Feedback collection**: Users can like or skip each recommendation,
  lightly tracked by nickname. This data is intended as training data for
  the next stage (a feedback-based re-ranking model).

## Tech Stack

Python, pandas, scikit-learn (StandardScaler, Euclidean-distance-based
k-NN), Streamlit, sentence-transformers (optional feature).

## Project Structure

```
stage2/
├── app.py                          # Streamlit web app (final UI)
├── main.py                         # CLI version (for checking the same recommendation logic as the app)
├── build_dataset.py                # Kaggle raw CSV -> cleaned dataset
├── recommend.py                    # Recommendation engine (song-based / context-based)
├── context_parser.py               # Natural-language sentence -> target audio-feature values
├── calibrate_embedding_threshold.py# Script for validating the embedding-match threshold
├── spotify_client.py               # (optional) Spotify Web API search integration
├── requirements.txt                # Core dependencies
├── requirements-embedding.txt      # Optional dependencies for embedding-based matching (heavy)
└── ISSUES.md                       # Log of problems encountered during development, their causes, and fixes
```

## Setup & Usage

### 1. Prepare the dataset

Download the [Spotify Tracks
Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
from Kaggle and save it as `data/spotify_tracks_dataset.csv` (the raw
dataset isn't included in this repo due to its size).

```
python3 build_dataset.py
```

Running this generates the cleaned dataset at `data/stage2_dataset.csv`.

### 2. Install dependencies

```
pip3 install -r requirements.txt
```

`requirements.txt` also installs the dependencies needed for
embedding-based semantic matching (including `sentence-transformers` and
torch) — this is intentional, since Streamlit Community Cloud only reads
this one file, and the setup ensures the embedding feature still works in
the deployed environment. If you'd rather keep things lightweight, just
delete the `-r requirements-embedding.txt` line at the bottom of
`requirements.txt` (the app then automatically falls back to rule-based
keyword matching only).

If you want to re-validate the embedding threshold after installing:

```
python3 calibrate_embedding_threshold.py
```

### 3. Run

```
streamlit run app.py
```

To quickly check just the logic via the CLI version, run `python3 main.py`.

## Development History

This project was built in four stages.

1. **stage1**: A minimal working version that clusters 10 songs using
   K-means.
2. **stage2**: Implemented content-based recommendation on the real
   Kaggle dataset. Discovered and fixed issues where cosine similarity
   was skewed by outlier features, and where results were mixed together
   due to a lack of genre filtering.
3. **stage3**: Built the Streamlit web UI and added like/skip feedback
   collection.
4. **stage4**: Strengthening the ML components — added embedding-based
   semantic matching to the context-text parser (in progress); a
   feedback-based re-ranking model (planned); reviving stage1's K-means
   as taste clustering (planned); quantitative evaluation (planned).

The full process of discovering problems, identifying root causes,
evaluating fixes, and re-validating them is logged chronologically in
[`ISSUES.md`](./ISSUES.md).

## Planned Re-ranking Model (Not Yet Trained)

The like/skip feedback collected through the app is meant to train a
personalized re-ranking model that sits on top of the current rule-based
recommendation engine, rather than replacing it.

- **Problem framing**: Binary classification — given a song's audio-feature
  vector (and the context it was recommended under), predict whether the
  user will like (1) or skip (0) it.
- **Features / labels**: The same audio features already used for
  recommendation (danceability, energy, valence, tempo, etc.) as input;
  the recorded like/skip as the label.
- **Training strategy**: Online (incremental) learning — update the
  existing model's weights with each new batch of feedback instead of
  retraining from scratch on the full dataset every time, since feedback
  naturally arrives one click at a time rather than in large batches.
- **Why it isn't trained yet (cold start)**: Model quality depends more on
  how many distinct situations (mood/context + artist combinations) the
  feedback covers than on the raw row count — a handful of situations with
  many repeated votes is weaker signal than a smaller number of votes
  spread across many distinct situations. That diversity threshold hasn't
  been reached yet, so the re-ranking model is intentionally not turned on.

## Future Plans

- Train and turn on the re-ranking model described above once feedback
  diversity is sufficient
- Reusing stage1's K-means for user-taste clustering
- Quantitative evaluation (e.g., precision@k)
