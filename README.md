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
- **LLM-assisted query normalization**: An optional sidebar toggle rewrites
  free-form input through an LLM (Groq) into the dictionary's standard
  vocabulary before rule-based matching runs, extending coverage to
  paraphrases, typos, and slang the fixed keyword list and embedding
  threshold alone would miss. See
  [LLM-Based Query Normalization](#llm-based-query-normalization) below for
  the design and evaluation.
- **Agentic tool-calling mode**: A third "Auto (AI picks)" tab lets an LLM
  (Groq, native tool calling/function calling) decide on its own whether a
  free-form sentence should go to the song-based or mood-based
  recommender, and extracts the arguments for whichever one it picks. See
  [Agentic Tool-Calling Routing](#agentic-tool-calling-routing) below.
- **Feedback collection**: Users can like or skip each recommendation,
  lightly tracked by nickname. This data trains the re-ranking model
  described below, which only activates once enough distinct situations
  have been collected.

## Tech Stack

Python, pandas, scikit-learn (StandardScaler, Euclidean-distance-based
k-NN), Streamlit, sentence-transformers (optional feature), Groq API
(optional feature).

## Project Structure

```
stage2/
├── app.py                          # Streamlit web app (final UI)
├── main.py                         # CLI version (for checking the same recommendation logic as the app)
├── build_dataset.py                # Kaggle raw CSV -> cleaned dataset
├── recommend.py                    # Recommendation engine (song-based / context-based)
├── context_parser.py               # Natural-language sentence -> target audio-feature values
├── llm_normalizer.py                # Optional LLM-based query normalization (Groq)
├── llm_agent.py                     # Agentic tool-calling router (Groq): picks song-based vs. mood-based recommendation
├── reranker.py                     # Feedback-trained re-ranking model (gated behind feedback diversity)
├── train_reranker.py               # Offline experiment script for the re-ranking model
├── calibrate_embedding_threshold.py# Script for validating the embedding-match threshold
├── spotify_client.py               # (optional) Spotify Web API search integration
├── test_llm_normalizer.py          # Validates normalize_with_llm() against real paraphrase inputs
├── test_llm_error_handling.py      # Validates graceful fallback when the Groq API fails
├── test_llm_pipeline_eval.py       # End-to-end evaluation of the full mood-matching pipeline
├── test_llm_agent_error_handling.py # Validates graceful fallback when tool-calling fails or returns malformed output
├── test_llm_agent_routing_eval.py  # Evaluates whether the agent picks the right tool for real inputs
├── requirements.txt                # Core dependencies
├── requirements-embedding.txt      # Optional dependencies for embedding-based matching (heavy)
├── requirements-llm.txt            # Optional dependencies for LLM-based query normalization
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
embedding-based semantic matching (`sentence-transformers` and torch) and
for LLM-based query normalization (`groq`) — this is intentional, since
Streamlit Community Cloud only reads this one file, and the setup ensures
both optional features still work in the deployed environment. If you'd
rather keep things lightweight, delete the `-r requirements-embedding.txt`
and/or `-r requirements-llm.txt` lines at the bottom of `requirements.txt`
(the app automatically falls back to rule-based keyword matching only for
whichever one you remove).

To actually use LLM-based normalization (locally or when deployed), also
set a `GROQ_API_KEY` — see
[LLM-Based Query Normalization](#llm-based-query-normalization) below.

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
   semantic matching to the context-text parser; trained a feedback-based
   re-ranking model and gated it behind a feedback-diversity threshold (see
   below); added an optional LLM-based query normalization step in front of
   the rule-based matcher (see below); reviving stage1's K-means as taste
   clustering (planned); broader quantitative evaluation (planned).

The full process of discovering problems, identifying root causes,
evaluating fixes, and re-validating them is logged chronologically in
[`ISSUES.md`](./ISSUES.md).

## Re-ranking Model (Gated by Feedback Diversity)

The like/skip feedback collected through the app trains a personalized
re-ranking model (`reranker.py`) that sits on top of the current
rule-based recommendation engine, rather than replacing it.

- **Problem framing**: Binary classification — given a song's audio-feature
  vector (and the context it was recommended under), predict whether the
  user will like (1) or skip (0) it.
- **Features / labels**: The same audio features already used for
  recommendation (danceability, energy, valence, tempo, etc.) as input;
  the recorded like/skip as the label.
- **A first experiment** (see `train_reranker.py` and `ISSUES.md`) trained
  a logistic regression model and evaluated it with grouped cross-validation
  (feedback from the same mood/artist situation is never split across
  train and test, to avoid an inflated score). At 17 distinct situations,
  it already beat a majority-class baseline (62.7% vs. 38.3% accuracy,
  AUC 0.72), but fold-to-fold accuracy still swung between 59% and 71%.
- **Gated in the app**: Because of that swing, the app's "re-rank using my
  taste" toggle in the sidebar stays locked until feedback covers at least
  `reranker.MIN_CONTEXTS` (currently 25) distinct mood/artist situations.
  Below that, the toggle is disabled and recommendations are unaffected;
  above it, the toggle unlocks and re-orders results by the model's
  predicted like-probability. The model retrains automatically as new
  feedback comes in.
- **Training strategy going forward**: Online (incremental) learning —
  update the existing model's weights with each new batch of feedback
  instead of retraining from scratch on the full dataset every time, since
  feedback naturally arrives one click at a time rather than in large
  batches. The current implementation retrains from scratch on each
  feedback-count change, which is cheap at this data size; incremental
  updates are a later optimization once the dataset grows.

## LLM-Based Query Normalization

The context-text parser matches free-form input against a fixed Korean
keyword dictionary (plus an embedding-based semantic fallback — see above).
Both of those still miss paraphrases, typos, and slang that are too far
from both the literal keyword list and the embedding model's calibrated
threshold. `llm_normalizer.py` adds an optional third stage in front of
those two that rewrites the input into the dictionary's own vocabulary
using an LLM, so the existing matching logic can pick it up unchanged.

- **Pipeline**: user input → (optional) LLM rewrite into standard
  vocabulary → rule-based substring matching (now sees both the original
  text and the LLM's rewrite) → embedding-based semantic matching (sees
  only the original text, since its threshold was calibrated against
  single natural sentences) → target audio-feature vector → recommendation.
- **Design rationale — LLM as translator, not decision-maker**: the LLM
  never sets audio-feature deltas directly. It only rewrites text, and
  that rewrite still has to land on a real dictionary entry to have any
  effect. This bounds the damage a hallucinated or malformed LLM response
  can do: the worst case is "no match found," falling back to the dataset
  average, never a corrupted or nonsensical target feature vector. The
  rest of the pipeline (keyword deltas, embedding threshold) stays fully
  deterministic and auditable.
- **Why Groq**: this step only has to rewrite a short sentence into
  existing vocabulary, which doesn't need a large, expensive model. Groq
  hosts open-weight models with a free tier that needs no card on file
  (exceeding the free rate limit returns a 429, not a bill). An Anthropic
  API based version was the first implementation (see `ISSUES.md`), but
  it required a minimum prepaid credit purchase, which wasn't worth it
  for a task this lightweight.
- **Toggle and gating**: a sidebar toggle ("Normalize with LLM") turns this
  step on for the "Find by mood" tab, off by default. It's enabled only
  when `llm_normalizer.is_llm_available()` returns true — the `groq`
  package is installed and `GROQ_API_KEY` is set — rather than behind a
  data-volume threshold like the re-ranking toggle, since this feature has
  no cold-start problem: it's either configured or it isn't.
- **Graceful degradation, verified not assumed**: every failure mode
  (missing package, missing key, rate limiting, connection errors, server
  errors, timeouts, empty or malformed responses) is caught inside
  `normalize_with_llm()` and turned into a plain `None`, so the parser
  falls back to rule-based + embedding matching only. `test_llm_error_handling.py`
  mocks every one of those failure modes and asserts something stronger
  than "doesn't crash": with the LLM call failing, `parse_context(use_llm=True)`
  produces output that is *identical* to `parse_context(use_llm=False)` —
  i.e., a broken or unreachable LLM has zero effect on the app's behavior,
  not just "no crash."
- **Evaluation**: `test_llm_pipeline_eval.py` runs the full pipeline
  (`parse_context` → `recommend_by_target`) against a mix of direct
  keyword matches, paraphrases that need the LLM rewrite, typos, slang,
  mixed-language input, a long input (to check the 300-character
  truncation inside `llm_normalizer.py` doesn't break direct keyword
  matching on the untruncated original text), a known limitation
  (negation — substring matching has no notion of "not," so "not sad"
  still matches "sad"; documented rather than silently wrong), and
  robustness-only cases (gibberish, English-only input, a prompt-injection
  attempt) that aren't expected to match anything but must not crash.
  **Result (run against the live Groq API, 2026-12-09): 11/11 (100%)
  keyword-matching cases passed, 7/7 (100%) robustness cases passed** —
  including the paraphrases that only resolve through the LLM rewrite
  (exercise, rainy/gloomy, breeze, slang-for-sad) and the long-input
  truncation-safety case. See `ISSUES.md` for the full run output.

## Agentic Tool-Calling Routing

The "Find by song" and "Find by mood" tabs above require the user to pick
the right tab themselves. `llm_agent.py` adds a third mode ("Auto (AI
picks)") where the LLM decides, on its own, which of the two underlying
recommendation functions to call, and extracts the arguments for it from
one free-form sentence — real agentic tool calling / function calling via
Groq's native tool-use API, not a prompt that just asks the model to
output structured text.

- **How it routes**: `llm_agent.TOOLS` defines two JSON-Schema function
  specs, `find_similar_song(title, artist)` and `search_by_mood(mood_text,
  artist)`, matching the two existing, already-tested entry points
  (`SongRecommender.recommend` and `context_parser.parse_context` →
  `SongRecommender.recommend_by_target`). `route_with_llm()` sends the
  user's sentence to Groq with `tools=TOOLS, tool_choice="required"`, reads
  back whichever single tool call the model makes (`gpt-oss-20b` supports
  tool use but not parallel tool calls, which is fine here since the model
  only ever needs to pick one), and parses its JSON arguments.
- **Design rationale — same hallucination boundary as the normalization
  step**: the LLM's only two possible actions are "call
  `find_similar_song` with these arguments" or "call `search_by_mood` with
  these arguments." It cannot set audio-feature deltas, cannot invent a
  third function, and never touches the recommendation math — every tool
  call still flows through the same deterministic `recommend.py` /
  `context_parser.py` code the manual tabs use. The agentic layer only
  automates *which* existing, already-validated function runs and *what
  arguments* it gets — not what it does once called.
- **Graceful degradation, verified not assumed**: `route_with_llm()`
  returns `None` — rather than raising — on every failure mode: missing
  `groq` package, missing API key, rate limiting, connection errors,
  server errors, timeouts, the model not calling any tool, the model
  naming an unrecognized tool, malformed (non-JSON or non-object)
  arguments, and missing or blank required fields (`title` /
  `mood_text`). `test_llm_agent_error_handling.py` mocks all of these
  (plus a positive-control case, to make sure a "that always returns None"
  bug couldn't pass the suite by accident) and asserts `route_with_llm()`
  never throws. When routing fails, the UI shows a plain message pointing
  the user back at the two manual tabs instead of silently doing nothing.
- **Evaluation**: `test_llm_agent_routing_eval.py` runs 25 realistic
  Korean inputs against the live Groq API (12 that name a specific
  song/artist and should route to `find_similar_song`, 13 that describe a
  mood/weather/activity with no real song named and should route to
  `search_by_mood`), plus 5 robustness-only cases (gibberish, whitespace,
  an unrelated question, a prompt-injection attempt, a one-word input)
  that aren't expected to route anywhere in particular but must never
  crash or return an unrecognized tool name. The set is deliberately
  adversarial, not just easy cases: 13 of the 25 routing cases pair a real
  song title or a named artist with mood/vibe words that could be mistaken
  for the deciding signal (e.g. a mood phrase first, a real title later;
  or an artist named with no actual title present), so the only reliable
  signal the router can use is whether a real song title appears at all.
  **Result (run against the live Groq API, 2026-12-11): all 25 routing
  cases passed (12 originally-easy + 13 newly-added ambiguous ones), and
  all 5 robustness cases passed — 30/30 overall.** The first run (against
  the original 12-case set) actually caught a real routing bug — a mood
  description phrased as "\<mood\>, find it among \<artist\>'s songs" was
  misrouted to `find_similar_song` with the mood text mistaken for a song
  title. Fixed by tightening the tool descriptions and system prompt to
  require an actual song title (not a mood/weather phrase) before routing
  to `find_similar_song`, and by raising `reasoning_effort` from `"low"`
  to `"medium"`; the fix was confirmed on re-run, then the eval was
  expanded from 12 to 25 routing cases (adding cases shaped like the exact
  pattern that failed, plus others) to make sure the fix generalized
  rather than just patching the one known case. See `ISSUES.md` for the
  full before/after.

## Future Plans

- Let the re-ranking model switch to online (incremental) updates instead
  of retraining from scratch on each new feedback entry, once the dataset
  is large enough for that to matter
- Reusing stage1's K-means for user-taste clustering
- Quantitative evaluation (e.g., precision@k)
