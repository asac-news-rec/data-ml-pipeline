"""학습과 추론 서버가 같이 쓰는 LightGBM 입력 행렬 조립.

training/train_lgbm.py와 serving/features.py가 이 파일 하나만 쓴다. 열 순서나 결측 채우기를
바꾸면 학습과 서빙이 함께 바뀐다. feast를 import하지 않는다(학습 이미지에서도 가볍게 쓰려고).
"""
import numpy as np
import pandas as pd

HEAD = ["article_age_h", "category", "hour", "hist_clicks", "hist_exposures",
        "hours_since_last_click", "already_opened", "already_seen"]
FILL_ZERO = ["hist_clicks", "hist_exposures", "already_opened", "already_seen"]
DIM = 768
# 옛 모델(pctr v1~v4)만 쓰는 열과 그 열에 넣는 값. position은 추론 때 알 수 없어(모든 후보를 1번 자리로 넣었다)
# 학습과 분포가 달라지므로 뺐다(11/29 멘토링). 옛 모델은 추론 때 넣던 값 그대로 채워 읽는다.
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


def is_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    try:
        return len(value) == 0
    except TypeError:
        return False


def to_matrix(df: pd.DataFrame, names: list[str] | None = None) -> np.ndarray:
    """일반 8 + u_emb 768 + a_emb 768. cold 임베딩은 NaN으로 둔다.

    names를 주면 그 모델의 열 순서로 만든다(옛 모델 열은 LEGACY_FILL 값으로 채운다).
    """
    columns = check_names(names) if names is not None else HEAD
    head = df[HEAD].astype("float64").copy()
    head[FILL_ZERO] = head[FILL_ZERO].fillna(0)
    for name, value in LEGACY_FILL.items():
        if name in columns:
            head[name] = value
    head = head[columns]

    def stack(col: str) -> np.ndarray:
        nan = np.full(DIM, np.nan, dtype=np.float32)
        return np.vstack([
            nan if is_missing(value) else np.asarray(value, dtype=np.float32)
            for value in df[col]
        ])

    return np.hstack([head.to_numpy(np.float32), stack("u_emb"), stack("a_emb")])
