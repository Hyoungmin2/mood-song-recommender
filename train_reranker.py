"""
stage4: 피드백 기반 재랭킹 모델 - 1차 실험 스크립트

좋아요/스킵 피드백(feedback.csv)과 곡의 오디오 특징(data/stage2_dataset.csv)을
합쳐서, 이진 분류(좋아요=1/스킵=0) 로지스틱 회귀 모델을 학습하고 검증한다.

중요: 같은 상황(context, 예: "시원한 바람|Justin bieber")에서 나온 피드백이
여러 개 있는데, 이걸 단순 랜덤 분할로 train/test에 섞으면 모델이 "외운" 것처럼
보여서 점수가 부풀려진다 (ISSUES.md "재랭킹 모델 1차 실험" 참고). 그래서
GroupKFold로 같은 context는 항상 train 아니면 test 한쪽에만 들어가도록 나눠서
검증한다. 아직 서로 다른 상황(context) 수가 적어서(실험 당시 17개) 결과는
참고용이고, 실제로 앱의 추천 로직에 적용하지는 않은 상태다.

사용법:
    python3 train_reranker.py
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

FEEDBACK_PATH = "feedback.csv"
DATASET_PATH = "data/stage2_dataset.csv"

FEATURE_COLS = [
    "danceability", "energy", "key", "loudness", "mode", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]


def load_training_data(feedback_path=FEEDBACK_PATH, dataset_path=DATASET_PATH):
    """피드백 행마다 (track_name, artists)로 데이터셋에서 오디오 특징을 찾아 붙인다."""
    fb = pd.read_csv(feedback_path)
    ds = pd.read_csv(dataset_path)

    # 같은 곡이 데이터셋에 중복 레코드로 남아있을 가능성에 대비해 첫 매치만 사용
    ds_dedup = ds.drop_duplicates(subset=["track_name", "artists"], keep="first")

    merged = fb.merge(
        ds_dedup[["track_name", "artists"] + FEATURE_COLS],
        on=["track_name", "artists"],
        how="left",
    )

    before = len(merged)
    merged = merged.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    dropped = before - len(merged)
    if dropped:
        print(f"오디오 특징을 찾지 못해 제외한 행: {dropped}개")

    X = merged[FEATURE_COLS].values
    y = (merged["label"] == "like").astype(int).values
    groups = merged["context"].values
    return X, y, groups


def evaluate_grouped_cv(X, y, groups, n_splits=5):
    """같은 context는 train/test 한쪽에만 들어가도록 나눠서 정직하게 검증한다."""
    n_splits = min(n_splits, len(set(groups)))
    gkf = GroupKFold(n_splits=n_splits)

    fold_accs, fold_aucs, dummy_accs = [], [], []
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        scaler = StandardScaler().fit(X_train)
        X_train_s = scaler.transform(X_train)
        X_test_s = scaler.transform(X_test)

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_s, y_train)
        preds = model.predict(X_test_s)
        acc = accuracy_score(y_test, preds)
        fold_accs.append(acc)

        if len(set(y_test)) > 1:
            probs = model.predict_proba(X_test_s)[:, 1]
            fold_aucs.append(roc_auc_score(y_test, probs))

        dummy = DummyClassifier(strategy="most_frequent").fit(X_train_s, y_train)
        dummy_acc = accuracy_score(y_test, dummy.predict(X_test_s))
        dummy_accs.append(dummy_acc)

        print(
            f"fold {fold}: test_n={len(test_idx)}, acc={acc:.3f}, "
            f"dummy_acc={dummy_acc:.3f}"
        )

    print()
    print(f"평균 grouped CV 정확도: {np.mean(fold_accs):.3f}")
    print(f"평균 다수결(dummy) 정확도: {np.mean(dummy_accs):.3f}")
    if fold_aucs:
        print(f"평균 grouped CV AUC: {np.mean(fold_aucs):.3f}")


def fit_full_model(X, y):
    """전체 데이터로 최종 모델을 학습하고 특징별 계수를 보여준다(참고용)."""
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(max_iter=1000).fit(scaler.transform(X), y)

    print("\n특징별 계수 (절댓값 큰 순 - 표본이 작아 아직 참고용):")
    coefs = sorted(zip(FEATURE_COLS, model.coef_[0]), key=lambda t: -abs(t[1]))
    for name, c in coefs:
        direction = "좋아요 쪽" if c > 0 else "스킵 쪽"
        print(f"  {name:18s} {c:+.3f}  ({direction})")

    return scaler, model


def main():
    X, y, groups = load_training_data()
    n_contexts = len(set(groups))
    print(f"학습 가능한 행: {len(X)}개 (좋아요 {y.sum()} / 스킵 {len(y) - y.sum()})")
    print(f"서로 다른 상황(context) 수: {n_contexts}개\n")

    evaluate_grouped_cv(X, y, groups)
    fit_full_model(X, y)


if __name__ == "__main__":
    main()
