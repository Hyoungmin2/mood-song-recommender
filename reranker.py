"""
stage4: 피드백 기반 재랭킹 모델을 실제 앱에 연결하는 모듈.

train_reranker.py에서 확인한 것처럼(ISSUES.md "재랭킹 모델 1차 실험" 참고),
서로 다른 상황(context) 수가 적을 때(그때 기준 17개) grouped CV 정확도가
폴드마다 59~71%로 흔들렸다. 지금 당장 전체 사용자에게 재랭킹을 켜버리면,
녹화된 몇 가지 상황 밖에서는 오히려 추천을 이상하게 망가뜨릴 위험이 크다.

그래서 이 모듈은 두 가지 역할만 한다:

1) 지금 feedback.csv의 상황 다양성이 MIN_CONTEXTS 이상인지 확인해서,
   앱의 재랭킹 토글을 켤 수 있는 상태인지 알려줌 (enough_data_for_rerank).
2) 조건을 만족할 때만 실제로 로지스틱 회귀를 학습해서, 추천 결과에 "좋아요
   확률" 점수를 매겨 재정렬함 (train_rerank_model, rerank_results).

MIN_CONTEXTS = 25는 엄밀한 통계적 기준이 아니라, 1차 실험 때 17개 상황에서
결과가 꽤 흔들렸던 걸 보고 "그보다는 좀 더 모이면 다시 켜보자"는 의미로 잡은
보수적인 체크포인트. 데이터가 쌓이는 추세를 봐가며 조정하면 됨.
"""
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from build_dataset import FEATURE_COLS

FEEDBACK_PATH = "feedback.csv"
MIN_CONTEXTS = 25


def _load_feedback_with_features(dataset_df, feedback_path=FEEDBACK_PATH):
    """feedback.csv의 각 행에 (track_name, artists)로 오디오 특징을 붙인다."""
    if not os.path.exists(feedback_path):
        return None

    fb = pd.read_csv(feedback_path)
    if fb.empty:
        return None

    ds_dedup = dataset_df.drop_duplicates(subset=["track_name", "artists"], keep="first")
    merged = fb.merge(
        ds_dedup[["track_name", "artists"] + FEATURE_COLS],
        on=["track_name", "artists"],
        how="left",
    )
    merged = merged.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    if merged.empty:
        return None
    return merged


def count_distinct_contexts(dataset_df, feedback_path=FEEDBACK_PATH):
    """지금까지 쌓인 피드백이 서로 다른 몇 개의 상황(context)에서 나왔는지."""
    merged = _load_feedback_with_features(dataset_df, feedback_path)
    if merged is None:
        return 0
    return int(merged["context"].nunique())


def enough_data_for_rerank(dataset_df, feedback_path=FEEDBACK_PATH):
    """재랭킹 토글을 켤 수 있는 상태인지. app.py는 이걸로 토글 활성화 여부를 정함."""
    return count_distinct_contexts(dataset_df, feedback_path) >= MIN_CONTEXTS


def train_rerank_model(dataset_df, feedback_path=FEEDBACK_PATH):
    """
    지금까지 쌓인 전체 피드백으로 재랭킹 모델을 학습한다.

    주의: 이 함수는 데이터가 적어도 그냥 학습해버린다 - 호출하는 쪽에서
    enough_data_for_rerank()로 먼저 조건을 확인한 뒤에만 불러야 함.
    """
    merged = _load_feedback_with_features(dataset_df, feedback_path)
    if merged is None:
        return None, None

    X = merged[FEATURE_COLS].values
    y = (merged["label"] == "like").astype(int).values

    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X), y)
    return scaler, model


def rerank_results(results_df, dataset_df, scaler, model):
    """
    recommend()/recommend_by_target()이 돌려준 결과(track_name, artists,
    track_genre, distance 컬럼)에 학습된 모델로 "좋아요 확률"(like_prob)을
    매겨서 그 순서로 재정렬한다. 원래 유클리드 거리 기반 순서는 결과
    DataFrame의 원래 행 순서에 들어있으므로 그대로 보존됨(필요하면
    reset_index(drop=True) 전에 참고 가능).

    데이터셋에서 오디오 특징을 못 찾은 행(이론상 거의 없음)은 재랭킹
    대상에서 빼고 맨 뒤로 보낸다 - 조용히 잘못된 순위를 매기는 것보다
    안전함.
    """
    ds_dedup = dataset_df.drop_duplicates(subset=["track_name", "artists"], keep="first")
    merged = results_df.merge(
        ds_dedup[["track_name", "artists"] + FEATURE_COLS],
        on=["track_name", "artists"],
        how="left",
    )

    missing = merged[FEATURE_COLS].isna().any(axis=1)
    ranked = merged[~missing].copy()
    unranked = merged[missing].copy()

    if not ranked.empty:
        X = ranked[FEATURE_COLS].values
        ranked["like_prob"] = model.predict_proba(scaler.transform(X))[:, 1]
        ranked = ranked.sort_values("like_prob", ascending=False)

    if not unranked.empty:
        unranked["like_prob"] = float("nan")

    final = pd.concat([ranked, unranked], ignore_index=True)
    return final.drop(columns=FEATURE_COLS)
