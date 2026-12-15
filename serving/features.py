"""Feast online feature 조회. 입력 행렬 조립은 serving/matrix.py에 있다.

경로가 둘이다. 둘이 같은 입력 행렬을 만드는지는 tests/test_serving_feature_cache.py가 비교한다.
- fetch_online + to_matrix: feature service 전체를 후보 수만큼 Feast로 읽는다(/v1/rank).
- cached_matrix: 기사 피처는 ArticleCache(메모리)에서 꺼내고, 요청에서는 독자 피처(1행)와
  독자×기사 피처(후보 수만큼, 정수 2개)만 Feast로 읽는다(/v1/recommend).
"""
import os
import re
import threading
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from feast import FeatureStore

from .matrix import DIM, FILL_ZERO, HEAD, feature_names, head_matrix, is_missing, to_matrix  # noqa: F401  (다른 모듈이 여기서 가져간다)

SERVICE = "ctr_lgbm_v1"
ARTICLE_ID = re.compile(r"^news-[0-9a-f]{32}$")
# cached_matrix가 Feast에서 읽는 피처. feature service ctr_lgbm_v1과 on-demand view request_context의 입력을 합친 것과 같다.
ARTICLE_FEATURES = ["article_profile:a_emb", "article_profile:category", "article_profile:published_ts"]
READER_FEATURES = ["reader_profile:u_emb", "reader_profile:hist_clicks", "reader_profile:last_click_ts",
                   "reader_activity:hist_exposures"]
PAIR_FEATURES = ["reader_article:already_opened", "reader_article:already_seen"]
CONTEXT_VIEW = "request_context"
# 기사 피처를 Feast에서 한 번에 읽는 기사 수와, 묶음 사이에 쉬는 시간(초). 백그라운드 갱신이 GIL을 오래 잡지 않게 나눈다.
ARTICLE_CHUNK = int(os.environ.get("ARTICLE_FEATURES_CHUNK", "200"))
ARTICLE_PAUSE_S = float(os.environ.get("ARTICLE_FEATURES_PAUSE_S", "0.02"))
# 이 주기(초)마다 캐시의 모든 기사를 다시 읽는다. 캐시 값이 Valkey와 다를 수 있는 시간을 5분 안으로 둔다.
# 그 사이에는 새 기사와 피처가 없던 기사만 읽는다.
ARTICLE_FULL_REFRESH_S = int(os.environ.get("ARTICLE_FEATURES_FULL_REFRESH_S", "300"))
NAN_EMB = np.full(DIM, np.nan, dtype=np.float32)


def fetch_online(store: FeatureStore, reader_id: str, candidates: list[str], request_time,
                 positions: list[int] | None = None) -> pd.DataFrame:
    """독자 1명 + 후보 기사 N건의 온라인 피처를 읽는다.

    position은 Feast 요청 값(exposure_request)이라 채워 보낸다. 모델 피처는 아니다(serving/matrix.py).
    """
    if positions is None:
        positions = list(range(1, len(candidates) + 1))
    rows = [
        {"reader_id": reader_id, "article_id": article_id,
         "request_ts": request_time.timestamp(), "position": position}
        for article_id, position in zip(candidates, positions)
    ]
    # allow_cache=True: 메모리의 registry를 쓴다. Feast 기본값(False)은 부를 때마다 registry 파일(GCS)을 새로 받는다.
    online = store.get_online_features(
        features=store.get_feature_service(SERVICE, allow_cache=True), entity_rows=rows,
    ).to_df()
    online["position"] = [row["position"] for row in rows]
    return online


def missing_flags(online: pd.DataFrame) -> tuple[bool, list[bool]]:
    """독자 피처가 전부 없는지, 기사별 임베딩이 없는지."""
    reader_missing = all(is_missing(value) for value in online["u_emb"])
    article_missing = [is_missing(value) for value in online["a_emb"]]
    return reader_missing, article_missing


# ── 기사 피처 캐시 (/v1/recommend) ──────────────────────────────────────
def nan_if_none(value) -> float:
    return float("nan") if value is None else float(value)


def fetch_articles(store: FeatureStore, article_ids: list[str], pause_s: float = 0.0) -> dict[str, tuple]:
    """기사별 (a_emb 또는 None, category, published_ts)를 Feast로 읽는다. 온라인 피처가 없으면 (None, NaN, NaN)."""
    out: dict[str, tuple] = {}
    for start in range(0, len(article_ids), ARTICLE_CHUNK):
        if start and pause_s:
            time.sleep(pause_s)
        chunk = article_ids[start:start + ARTICLE_CHUNK]
        got = store.get_online_features(
            features=ARTICLE_FEATURES, entity_rows=[{"article_id": article_id} for article_id in chunk]).to_dict()
        for article_id, emb, category, published_ts in zip(got["article_id"], got["a_emb"], got["category"],
                                                           got["published_ts"]):
            out[article_id] = (None if is_missing(emb) else np.asarray(emb, dtype=np.float32),
                               nan_if_none(category), nan_if_none(published_ts))
    return out


def incomplete(row: tuple) -> bool:
    """임베딩·category·published_ts 중 하나라도 비어 있나."""
    return row[0] is None or np.isnan(row[1]) or np.isnan(row[2])


class ArticleCache:
    """후보 목록에 있는 기사의 온라인 피처(article_profile)를 메모리에 둔다.

    기사 피처는 독자와 상관없고 매시 materialize DAG만 바꾼다. serving/refresh.py의 백그라운드 작업이
    refresh()로 채우고, 요청은 get()으로 꺼낸다. refresh()는 새 dict를 다 만든 뒤 한 번에 바꿔 끼운다.
    """

    def __init__(self, full_refresh_s: float = ARTICLE_FULL_REFRESH_S, clock=time.monotonic):
        self.full_refresh_s = full_refresh_s
        self.clock = clock
        self.rows: dict[str, tuple] = {}
        self.full_at: float | None = None   # 모든 기사를 마지막으로 다시 읽은 시각
        self.lock = threading.Lock()        # refresh()를 한 번에 하나만 돌린다

    def refresh(self, store: FeatureStore, article_ids: list[str], pause_s: float = ARTICLE_PAUSE_S) -> int | None:
        """article_ids의 피처를 채운다. 읽은 기사 수를 돌려준다.

        평소에는 캐시에 없는 기사와 피처가 하나라도 비어 있던 기사만 읽는다(다음 materialize 때 생길 수 있다).
        full_refresh_s초가 지났으면 모두 다시 읽는다. article_ids에 없는 기사는 캐시에서 뺀다.
        다른 스레드가 refresh() 중이면(시작할 때 시간 초과로 기다리지 않은 스레드 등) 읽지 않고 None을 돌려준다.
        """
        if not self.lock.acquire(blocking=False):
            return None
        try:
            return self._refresh(store, article_ids, pause_s)
        finally:
            self.lock.release()

    def _refresh(self, store: FeatureStore, article_ids: list[str], pause_s: float) -> int:
        now, rows = self.clock(), self.rows
        full = self.full_at is None or now - self.full_at >= self.full_refresh_s
        wanted = [a for a in article_ids if full or a not in rows or incomplete(rows[a])]
        fetched = fetch_articles(store, wanted, pause_s)
        self.rows = {a: fetched[a] if a in fetched else rows[a] for a in article_ids}
        if full:
            self.full_at = now
        return len(wanted)

    def get(self, store: FeatureStore, article_ids: list[str]) -> list[tuple]:
        """article_ids 순서의 (a_emb 또는 None, category, published_ts). 캐시에 없는 기사는 이 요청에서 Feast로 읽는다."""
        rows = self.rows
        absent = [a for a in article_ids if a not in rows]
        extra = fetch_articles(store, absent) if absent else {}
        return [rows[a] if a in rows else extra[a] for a in article_ids]


@lru_cache(maxsize=2)
def context_transform(store: FeatureStore):
    """registry에 등록된 on-demand view request_context의 함수. registry에서 꺼내 푸는 데 몇 ms가 들어 store마다 한 번만 한다.

    serving/refresh.py가 registry를 다시 읽으면 store가 새것으로 바뀌므로 그때 다시 꺼낸다."""
    return store.get_on_demand_feature_view(CONTEXT_VIEW, allow_registry_cache=True).feature_transformation.udf


def cached_matrix(store: FeatureStore, articles: ArticleCache, reader_id: str, candidates: list[str],
                  request_time, position: int, names: list[str] | None = None) -> np.ndarray:
    """독자 1명 + 후보 기사 N건의 모델 입력 행렬. to_matrix(fetch_online(...), names)과 값이 같다.

    names는 모델의 feature 이름이다(serving/matrix.py check_names). 옛 열 모델(position 열)이면 그 자리에
    LEGACY_FILL 값(1)이 들어간다. position 인자는 Feast 요청 값이고 지금 열 모델 점수에는 쓰이지 않는다.

    request_context(기사 나이·시간대·마지막 클릭 뒤 시간)는 registry에 등록된 on-demand view의 함수를 그대로 부른다.
    학습(get_historical_features)과 fetch_online이 쓰는 것과 같은 함수다.
    """
    rows = articles.get(store, candidates)
    reader = store.get_online_features(features=READER_FEATURES, entity_rows=[{"reader_id": reader_id}]).to_dict()
    pairs = store.get_online_features(
        features=PAIR_FEATURES,
        entity_rows=[{"reader_id": reader_id, "article_id": article_id} for article_id in candidates]).to_dict()
    n = len(candidates)
    context = context_transform(store)(pd.DataFrame({
        "request_ts": np.full(n, request_time.timestamp(), dtype="float64"),
        "published_ts": np.array([row[2] for row in rows], dtype="float64"),
        "last_click_ts": np.full(n, nan_if_none(reader["last_click_ts"][0]), dtype="float64"),
    }))
    head = pd.DataFrame({
        "position": np.full(n, position),
        "article_age_h": context["article_age_h"].to_numpy(),
        "category": [row[1] for row in rows],
        "hour": context["hour"].to_numpy(),
        "hist_clicks": [reader["hist_clicks"][0]] * n,
        "hist_exposures": [reader["hist_exposures"][0]] * n,
        "hours_since_last_click": context["hours_since_last_click"].to_numpy(),
        "already_opened": pairs["already_opened"],
        "already_seen": pairs["already_seen"],
    })
    u_emb = reader["u_emb"][0]
    u_row = NAN_EMB if is_missing(u_emb) else np.asarray(u_emb, dtype=np.float32)
    a_emb = np.vstack([NAN_EMB if row[0] is None else row[0] for row in rows])
    return np.hstack([head_matrix(head, names), np.tile(u_row, (n, 1)), a_emb])
