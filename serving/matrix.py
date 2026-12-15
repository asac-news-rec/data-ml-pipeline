"""학습과 추론 서버가 같이 쓰는 모델(LightGBM·XGBoost) 입력 행렬 조립.

training/train_lgbm.py·training/train_xgb.py와 serving/features.py가 이 파일 하나만 쓴다. 열 순서나 결측 채우기를
바꾸면 학습과 서빙이 함께 바뀐다. feast를 import하지 않는다(학습 이미지에서도 가볍게 쓰려고).
"""
import numpy as np
import pandas as pd

HEAD = ["article_age_h", "category", "hour", "hist_clicks", "hist_exposures",
        "hours_since_last_click", "already_opened", "already_seen"]
FILL_ZERO = ["hist_clicks", "hist_exposures", "already_opened", "already_seen"]
DIM = 768
# 옛 모델(position 열을 넣어 학습한 pctr·pctr_xgb 버전)만 쓰는 열과 그 열에 넣는 값. position은 추론 때 알 수 없어
# (/v1/recommend는 모든 후보를 1번 자리로 넣었다) 학습과 분포가 달라지므로 뺐다(11/29 멘토링).
# 옛 모델은 /v1/recommend가 넣던 값 그대로 채워 읽는다. 그래서 같은 옛 모델의 /v1/recommend 점수는 바뀌지 않는다.
LEGACY_FILL = {"position": 1.0}


def feature_names() -> list[str]:
    return HEAD + embedding_names()


def embedding_names() -> list[str]:
    return [f"u_emb_{i}" for i in range(DIM)] + [f"a_emb_{i}" for i in range(DIM)]


def check_names(names: list[str]) -> list[str]:
    """모델의 feature 이름이 지금 열 또는 옛 열(LEGACY_FILL 앞에 붙은 형태)과 순서까지 같은지 본다.

    열 순서가 다르면 점수가 조용히 틀린다. 맞으면 일반 열 이름(임베딩 앞부분)을 돌려준다.
    """
    head = list(names[:len(names) - 2 * DIM])
    legacy = [n for n in LEGACY_FILL if n in head]
    if list(names[len(head):]) != embedding_names() or head != legacy + HEAD:
        raise ValueError("모델 feature 이름·순서가 serving/matrix.py와 다르다")
    return head


def is_legacy(names: list[str]) -> bool:
    """옛 열(LEGACY_FILL 열 포함) 모델인가. check_names를 통과한 names에만 쓴다."""
    return any(name in LEGACY_FILL for name in names[:len(names) - 2 * DIM])


def is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    try:
        return len(value) == 0
    except TypeError:
        return False


def head_matrix(df: pd.DataFrame, names: list[str] | None = None, request_position: bool = False) -> np.ndarray:
    """일반 열(HEAD 순서, names를 주면 그 모델의 일반 열 순서). FILL_ZERO 열의 결측은 0, 나머지 결측은 NaN으로 둔다.

    옛 모델 열(position)은 LEGACY_FILL 값(1)으로 채운다. request_position=True면 고정값 대신 df의 같은 이름 열
    (요청 순번·기록된 노출 자리)을 넣는다. /v1/rank(요청 순번이 계약이다)와 학습의 참고 지표만 쓴다.
    지금 열 모델에는 아무 영향이 없다.
    """
    columns = check_names(names) if names is not None else HEAD
    head = df[HEAD].astype("float64").copy()
    head[FILL_ZERO] = head[FILL_ZERO].fillna(0)
    for name, value in LEGACY_FILL.items():
        if name in columns:
            head[name] = df[name].astype("float64") if request_position else value
    return head[columns].to_numpy(np.float32)


def to_matrix(df: pd.DataFrame, names: list[str] | None = None, request_position: bool = False) -> np.ndarray:
    """일반 8 + u_emb 768 + a_emb 768. cold 임베딩은 NaN으로 둔다. names·request_position은 head_matrix와 같다."""

    def stack(col: str) -> np.ndarray:
        nan = np.full(DIM, np.nan, dtype=np.float32)
        return np.vstack([
            nan if is_missing(value) else np.asarray(value, dtype=np.float32)
            for value in df[col]
        ])

    return np.hstack([head_matrix(df, names, request_position), stack("u_emb"), stack("a_emb")])
