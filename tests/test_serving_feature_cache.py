"""기사 피처 캐시(serving/features.py ArticleCache·cached_matrix).

핵심은 학습–서빙 일관성이다: 캐시 경로(cached_matrix)의 모델 입력 행렬이 Feast로 모두 읽는 경로
(to_matrix(fetch_online(...)))와 dtype·shape·값(NaN 위치 포함)까지 같아야 한다.
실제 정의(features/feast/feature_repo/definitions.py)를 임시 registry에 등록하고 SQLite online store에 값을 써서 비교한다.
"""
import importlib.util
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    import pandas as pd
    from feast import FeatureStore
    from feast.infra.registry.file import FileRegistryStore
    from feast.repo_config import load_repo_config
    from serving import app as A
    from serving import features as F
    from serving import recommend as R
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")

REPO = Path(__file__).resolve().parents[1] / "features/feast/feature_repo"
YAML = """project: news_rec
provider: local
registry: registry.db
offline_store:
  type: file
online_store:
  type: sqlite
  path: online_store.db
entity_key_serialization_version: 3
"""
NOW = datetime(2026, 12, 10, 3, 30, tzinfo=timezone.utc)
N = 40
IDS = [f"news-{i:032x}" for i in range(N)]
NO_FEATURES = IDS[5]            # online store에 행이 없는 기사
LATE = "news-" + "e" * 32       # 처음에는 행이 없다가 나중에 materialize되는 기사(이 테스트 하나만 쓴다)
UNKNOWN = "news-" + "f" * 32    # 후보 목록에도 online store에도 없는 기사
# 필드 일부만 비어 있는 기사: category 없음, published_ts 없음, 빈 임베딩, 임베딩 null
ODD = ["news-" + c * 32 for c in "abcd"]
READERS = ["reader-full", "reader-no-clicks", "reader-activity-only", "reader-unknown", "reader-empty-emb"]
KST = timezone(timedelta(hours=9))


def article_rows(ids, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "article_id": ids,
        "a_emb": list(rng.normal(size=(len(ids), F.DIM)).astype(np.float32)),
        "category": rng.integers(0, 8, len(ids)),
        "published_ts": NOW.timestamp() - rng.uniform(60, 7 * 86400, len(ids)),
        "event_timestamp": pd.Timestamp(NOW),
    })


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        shutil.copy(REPO / "definitions.py", cls.tmp / "definitions.py")
        (cls.tmp / "feature_store.yaml").write_text(YAML)
        spec = importlib.util.spec_from_file_location("feast_definitions_under_test", cls.tmp / "definitions.py")
        d = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(d)
        config = load_repo_config(cls.tmp, cls.tmp / "feature_store.yaml")
        config.registry.cache_ttl_seconds = 0   # serving/app.py load_store와 같다
        cls.store = store = FeatureStore(repo_path=str(cls.tmp), config=config)
        store.apply([d.reader, d.article, d.article_profile, d.reader_profile, d.reader_activity, d.reader_article,
                     d.request_context, d.ctr_lgbm_v1])

        rng = np.random.default_rng(0)
        stamp = pd.Timestamp(NOW)
        store.write_to_online_store("article_profile", article_rows([a for a in IDS if a != NO_FEATURES], 1))
        emb = article_rows(ODD, 4)["a_emb"].tolist()
        for frame in (
            pd.DataFrame({"article_id": [ODD[0]], "a_emb": [emb[0]], "category": [None],
                          "published_ts": [NOW.timestamp() - 100.25]}).astype({"category": "Int64"}),
            pd.DataFrame({"article_id": [ODD[1]], "a_emb": [emb[1]], "category": [3],
                          "published_ts": [None]}).astype({"published_ts": "float64"}),
            pd.DataFrame({"article_id": [ODD[2]], "a_emb": [np.array([], dtype=np.float32)], "category": [3],
                          "published_ts": [NOW.timestamp() - 5]}),
            pd.DataFrame({"article_id": [ODD[3]], "a_emb": [None], "category": [2],
                          "published_ts": [NOW.timestamp() + 3600]}),
        ):
            store.write_to_online_store("article_profile", frame.assign(event_timestamp=stamp))
        store.write_to_online_store("reader_profile", pd.DataFrame({
            "reader_id": ["reader-empty-emb"], "u_emb": [np.array([], dtype=np.float32)], "hist_clicks": [None],
            "last_click_ts": [NOW.timestamp() + 50], "event_timestamp": stamp}).astype({"hist_clicks": "Int64"}))
        store.write_to_online_store("reader_article", pd.DataFrame({
            "reader_id": "reader-empty-emb", "article_id": ODD[:2], "already_opened": [None, 1],
            "already_seen": [1, None], "event_timestamp": stamp}).astype(
                {"already_opened": "Int64", "already_seen": "Int64"}))
        store.write_to_online_store("reader_profile", pd.DataFrame({
            "reader_id": ["reader-full", "reader-no-clicks"],
            "u_emb": list(rng.normal(size=(2, F.DIM)).astype(np.float32)),
            "hist_clicks": [37, 0],
            "last_click_ts": [NOW.timestamp() - 5400.5, None],   # 클릭이 없으면 마지막 클릭 시각도 없다
            "event_timestamp": stamp,
        }))
        store.write_to_online_store("reader_activity", pd.DataFrame({
            "reader_id": ["reader-full", "reader-activity-only"], "hist_exposures": [412, 9], "event_timestamp": stamp}))
        store.write_to_online_store("reader_article", pd.DataFrame({
            "reader_id": "reader-full", "article_id": IDS[:12] + [NO_FEATURES + "x"],
            "already_opened": [1, 0, 1] + [0] * 10, "already_seen": [1] * 13, "event_timestamp": stamp}))
        store.get_feature_service(F.SERVICE, allow_cache=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def feast_path(self, reader_id, candidates, request_time=NOW, position=1) -> np.ndarray:
        online = F.fetch_online(self.store, reader_id, candidates, request_time, [position] * len(candidates))
        return F.to_matrix(online)

    def assert_same(self, new: np.ndarray, old: np.ndarray):
        self.assertEqual(new.dtype, old.dtype)
        self.assertEqual(new.shape, old.shape)
        self.assertEqual(old.shape[1], len(F.feature_names()))
        # 비트까지 같아야 한다. NaN은 같은 자리에 있어야 한다.
        self.assertTrue(np.array_equal(new, old, equal_nan=True),
                        f"다른 cell {np.argwhere(~((new == old) | (np.isnan(new) & np.isnan(old))))[:5].tolist()}")

    def warm_cache(self, ids=IDS) -> F.ArticleCache:
        cache = F.ArticleCache()
        cache.refresh(self.store, list(ids), pause_s=0)
        return cache

    def test_matrix_equals_feast_path(self):
        """독자 4종(피처 있음, 클릭 없음, 프로필 없음, 전혀 없음) × 후보 3종. 피처 없는 기사와 형식이 맞는 모르는 기사도 넣는다."""
        cache = self.warm_cache()
        orders = (IDS, IDS[::-1][:17] + [UNKNOWN], [NO_FEATURES], ODD + IDS[:3], [ODD[1]])
        for reader_id in READERS:
            for candidates in orders:
                with self.subTest(reader=reader_id, n=len(candidates)):
                    old = self.feast_path(reader_id, candidates)
                    self.assert_same(F.cached_matrix(self.store, cache, reader_id, candidates, NOW, 1), old)
        # 비교가 빈 값끼리 한 것이 아닌지: 독자 임베딩·기사 임베딩·이력 피처가 실제로 들어 있다
        full = self.feast_path("reader-full", IDS)
        head = dict(zip(F.HEAD, full.T))
        self.assertFalse(np.isnan(full[:, len(F.HEAD)]).any())                       # u_emb 있음
        self.assertEqual(int(np.isnan(full[:, len(F.HEAD) + F.DIM]).sum()), 1)       # a_emb 없는 기사 1건(NO_FEATURES)
        self.assertEqual((head["hist_clicks"][0], head["hist_exposures"][0]), (37, 412))
        self.assertEqual((int(head["already_opened"].sum()), int(head["already_seen"].sum())), (2, 12))
        self.assertAlmostEqual(float(head["hours_since_last_click"][0]), 5400.5 / 3600, places=5)
        self.assertEqual(set(head["hour"]), {12.0})                                  # 03:30 UTC = 12시 KST
        cold = self.feast_path("reader-unknown", IDS)
        self.assertTrue(np.isnan(cold[:, len(F.HEAD)]).all())                        # 신규 독자: u_emb NaN
        self.assertTrue(np.isnan(dict(zip(F.HEAD, cold.T))["hours_since_last_click"]).all())

    def test_request_time_and_position_follow_request(self):
        """소수 초(서버는 datetime.now를 넣는다), KST, 시간대 없는 시각, KST 자정 경계에서도 같다."""
        cache = self.warm_cache(IDS + ODD)
        times = ((NOW + timedelta(hours=7, seconds=13), 1), (NOW - timedelta(days=2), 9),
                 (NOW + timedelta(microseconds=123457), 1), (NOW.astimezone(KST), 1), (NOW.replace(tzinfo=None), 1),
                 (datetime(2026, 12, 10, 14, 59, 59, 999999, tzinfo=timezone.utc), 1),
                 (datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc), 0))
        for request_time, position in times:
            with self.subTest(request_time=request_time, position=position):
                old = self.feast_path("reader-full", IDS + ODD, request_time, position)
                new = F.cached_matrix(self.store, cache, "reader-full", IDS + ODD, request_time, position)
                self.assert_same(new, old)

    def test_refresh_in_several_chunks_keeps_each_article_its_own_features(self):
        """시작할 때 후보 5,000건은 ARTICLE_CHUNK건씩 나눠 읽는다. 묶음 경계를 지나도 기사와 피처가 어긋나지 않는다."""
        with patch.object(F, "ARTICLE_CHUNK", 7):
            cache = self.warm_cache(IDS + ODD)
            with patch.object(self.store, "get_online_features", wraps=self.store.get_online_features) as get:
                partial = F.cached_matrix(self.store, F.ArticleCache(), "reader-full", IDS + ODD, NOW, 1)
            self.assertEqual(get.call_count, 7 + 2)   # 기사 44건을 7건씩 7번 + 독자 + 독자×기사
        old = self.feast_path("reader-full", IDS + ODD)
        self.assert_same(F.cached_matrix(self.store, cache, "reader-full", IDS + ODD, NOW, 1), old)
        self.assert_same(partial, old)

    def test_articles_not_in_cache_are_read_in_request(self):
        """캐시가 비었거나 일부만 있어도 값은 같다. 없는 기사만 그 요청에서 Feast로 읽고 캐시는 바꾸지 않는다."""
        for cached_ids in ([], IDS[:10], IDS[30:]):
            with self.subTest(cached=len(cached_ids)):
                cache = self.warm_cache(cached_ids)
                with patch.object(F, "fetch_articles", wraps=F.fetch_articles) as fetch:
                    new = F.cached_matrix(self.store, cache, "reader-full", IDS, NOW, 1)
                self.assertEqual(fetch.call_args.args[1], [a for a in IDS if a not in cached_ids])
                self.assert_same(new, self.feast_path("reader-full", IDS))
                self.assertEqual(set(cache.rows), set(cached_ids))

    def test_warm_cache_reads_no_article_features_and_no_registry_file(self):
        cache = self.warm_cache()
        F.cached_matrix(self.store, cache, "reader-full", IDS, NOW, 1)   # request_context 함수를 한 번 꺼내 둔다
        with patch.object(F, "fetch_articles") as fetch, \
                patch.object(FileRegistryStore, "get_registry_proto", side_effect=AssertionError("registry 파일을 읽었다")), \
                patch.object(self.store, "get_online_features", wraps=self.store.get_online_features) as get:
            F.cached_matrix(self.store, cache, "reader-full", IDS, NOW, 1)
        fetch.assert_not_called()
        # 독자 1행 + 독자×기사 N행, 두 번만 읽는다
        self.assertEqual([(c.kwargs["features"], len(c.kwargs["entity_rows"])) for c in get.call_args_list],
                         [(F.READER_FEATURES, 1), (F.PAIR_FEATURES, N)])

    def test_cache_features_cover_the_feature_service(self):
        """feature service ctr_lgbm_v1에 피처가 늘거나 이름이 바뀌면 캐시 경로도 같이 고쳐야 한다."""
        online = F.fetch_online(self.store, "reader-full", IDS[:1], NOW)
        served = set(online.columns) - {"reader_id", "article_id"}
        # position은 Feast 요청 값(exposure_request)이라 online에 있지만 모델 피처(HEAD)는 아니다(#71).
        self.assertEqual(served, set(F.HEAD) | {"u_emb", "a_emb", "position"})
        read = {ref.split(":")[1] for ref in F.ARTICLE_FEATURES + F.READER_FEATURES + F.PAIR_FEATURES}
        context = {"article_age_h", "hour", "hours_since_last_click"}
        self.assertEqual((served - {"position"} - context) | {"published_ts", "last_click_ts"}, read)

    def test_refresh_reads_only_new_and_missing_until_full_refresh(self):
        clock = MagicMock(return_value=0.0)
        cache = F.ArticleCache(full_refresh_s=3600, clock=clock)
        with patch.object(F, "fetch_articles", wraps=F.fetch_articles) as fetch:
            self.assertEqual(cache.refresh(self.store, IDS[:20], pause_s=0), 20)       # 처음: 모두
            clock.return_value = 60.0
            cache.refresh(self.store, IDS[10:30], pause_s=0)                           # 새 기사 10건 + 임베딩 없던 기사
            self.assertEqual(fetch.call_args.args[1], IDS[20:30])                      # 새 기사만. NO_FEATURES는 후보에서 빠졌다
            self.assertEqual(set(cache.rows), set(IDS[10:30]))                         # 후보에서 빠진 기사는 버린다
            cache.refresh(self.store, IDS, pause_s=0)
            self.assertEqual(fetch.call_args.args[1], IDS[:10] + IDS[30:])
            cache.refresh(self.store, IDS, pause_s=0)
            self.assertEqual(fetch.call_args.args[1], [NO_FEATURES])                   # 임베딩 없는 기사는 매번 다시 본다
            cache.refresh(self.store, ODD + IDS[:2], pause_s=0)
            cache.refresh(self.store, ODD + IDS[:2], pause_s=0)
            self.assertEqual(fetch.call_args.args[1], ODD)                             # 피처가 하나라도 빈 기사도 다시 본다
            clock.return_value = 3600.0
            self.assertEqual(cache.refresh(self.store, IDS, pause_s=0), N)             # 1시간 뒤: 모두 다시

    def test_refresh_is_skipped_while_another_refresh_runs(self):
        cache = F.ArticleCache()
        with patch.object(F, "fetch_articles", wraps=F.fetch_articles) as fetch:
            with cache.lock:                                                           # 다른 스레드가 채우는 중
                self.assertIsNone(cache.refresh(self.store, IDS, pause_s=0))
            fetch.assert_not_called()
            self.assertEqual(cache.rows, {})
            self.assertEqual(cache.refresh(self.store, IDS, pause_s=0), N)             # 끝나면 다시 채운다

    def test_failed_refresh_releases_lock(self):
        cache = F.ArticleCache()
        with patch.object(F, "fetch_articles", side_effect=ConnectionError("valkey down")):
            with self.assertRaises(ConnectionError):
                cache.refresh(self.store, IDS, pause_s=0)
        self.assertFalse(cache.lock.locked())

    def test_article_materialized_later_shows_up_after_refresh(self):
        """materialize로 새로 생긴 기사 피처는 다음 refresh 뒤에 보인다. 그 전에는 '피처 없음'으로 점수를 낸다."""
        cache = self.warm_cache(IDS + [LATE])
        col = len(F.HEAD) + F.DIM
        before = F.cached_matrix(self.store, cache, "reader-full", [LATE], NOW, 1)
        self.assertTrue(np.isnan(before[0, col]))
        self.store.write_to_online_store("article_profile", article_rows([LATE], 2))
        stale = F.cached_matrix(self.store, cache, "reader-full", [LATE], NOW, 1)
        self.assertTrue(np.isnan(stale[0, col]))                                   # 아직 캐시의 옛 값
        cache.refresh(self.store, IDS + [LATE], pause_s=0)
        fresh = F.cached_matrix(self.store, cache, "reader-full", [LATE], NOW, 1)
        self.assertFalse(np.isnan(fresh[0, col]))
        self.assert_same(fresh, self.feast_path("reader-full", [LATE]))

    def test_legacy_position_model_matches_feast_path(self):
        """옛 열 모델(position + 지금 열)도 캐시 경로와 Feast 경로의 행렬이 같고, position 자리는 1이다(#71)."""
        legacy = ["position"] + F.feature_names()
        cache = self.warm_cache()
        cached = F.cached_matrix(self.store, cache, "reader-full", IDS, NOW, 1, legacy)
        online = F.fetch_online(self.store, "reader-full", IDS, NOW, [1] * len(IDS))
        feast = F.to_matrix(online, legacy)
        self.assertEqual(cached.shape, (len(IDS), len(legacy)))
        np.testing.assert_array_equal(cached, feast)
        np.testing.assert_array_equal(cached[:, 0], np.ones(len(IDS), dtype=np.float32))
        # position을 뺀 나머지 열은 지금 열 모델의 행렬과 같다
        np.testing.assert_array_equal(cached[:, 1:], F.cached_matrix(self.store, cache, "reader-full", IDS, NOW, 1))

    def test_failed_refresh_keeps_old_rows(self):
        cache = self.warm_cache()
        rows = cache.rows
        with patch.object(F, "fetch_articles", side_effect=ConnectionError("valkey down")):
            with self.assertRaises(ConnectionError):
                cache.refresh(self.store, IDS, pause_s=0)
        self.assertIs(cache.rows, rows)

    def test_recommend_scores_equal_with_and_without_cache(self):
        """/v1/recommend 응답(순서·점수)이 캐시를 켜든 끄든 같다. 모델은 입력 행렬 전체에 따라 점수를 낸다."""
        weights = np.random.default_rng(3).normal(size=len(F.feature_names()))

        def predict(matrix):
            return 1 / (1 + np.exp(-np.nan_to_num(matrix, nan=0.25) @ weights / 40))
        pool = R.CandidatePool("x", reader=lambda _: '{"articles": %s}' % str([
            {"article_id": a, "category": "정치", "subcategory": None, "published_at": f"2026-12-09T00:{i:02d}:00+00:00"}
            for i, a in enumerate(IDS)]).replace("'", '"').replace("None", "null"))
        pool.load()
        saved = {name: getattr(A.app.state, name, None) for name in ("ready", "store", "router", "pool", "lists", "articles")}
        results = []
        try:
            A.app.state.ready, A.app.state.store, A.app.state.pool = True, self.store, pool
            from serving.ab import Arm, Config, Router
            A.app.state.router = Router(Config("e", "s", (Arm("control", "pctr", "champion", 100),)),
                                        {"control": MagicMock(version="pctr@test", predict=predict,
                                                              feature_names=F.feature_names)})
            with patch.object(A, "datetime", MagicMock(now=MagicMock(return_value=NOW))):
                for cache in (None, self.warm_cache()):
                    A.app.state.articles, A.app.state.lists = cache, R.MemoryLists()
                    items = A.recommend(A.RecommendRequest(reader_id="reader-full", size=N)).items
                    results.append([(i.article_id, i.score, i.position) for i in items])
        finally:
            for name, value in saved.items():
                setattr(A.app.state, name, value)
        self.assertEqual(len(results[0]), N)
        self.assertGreater(len({score for _, score, _ in results[0]}), N // 2)
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
