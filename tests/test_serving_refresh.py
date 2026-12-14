"""요청 밖 주기 갱신(serving/refresh.py): 후보 목록·Feast registry·기사 피처 캐시를 백그라운드에서 다시 읽고, 요청은 GCS를 부르지 않는다."""
import asyncio
import gc
import json
import logging
import threading
import time
from contextlib import ExitStack
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    from serving import app as A
    from serving import recommend as R
    from serving import refresh
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")

LOG = logging.getLogger("test.refresh")


def articles(prefix: str, n: int = 3) -> list[dict]:
    return [{"article_id": f"news-{prefix}{i:031x}", "category": "정치", "published_at": f"2026-12-0{i + 1}T00:00:00Z"}
            for i in range(n)]


class Source:
    """GCS candidates.json 대신. versions를 차례로 돌려주고 Exception이면 던진다."""

    def __init__(self, *versions):
        self.versions = list(versions)
        self.calls = 0

    def __call__(self, _path):
        value = self.versions[min(self.calls, len(self.versions) - 1)]
        self.calls += 1
        if isinstance(value, Exception):
            raise value
        return json.dumps({"articles": value})


def state(source, store=None, articles=None) -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(pool=R.CandidatePool("x", reader=source), store=store,
                                                 articles=articles))


def ids(prefix: str, n: int = 3) -> list[str]:
    """CandidatePool.load()가 정렬한 순서(최신순)의 기사 ID."""
    return [a["article_id"] for a in articles(prefix, n)][::-1]


async def until(check, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError("시간 안에 조건이 맞지 않았다")
        await asyncio.sleep(0.005)


class Refresh(unittest.TestCase):
    def test_background_refresh_replaces_snapshot(self):
        first, second = articles("a"), articles("b")
        source = Source(first, second)
        app = state(source)

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=0.02, registry_s=60):
                self.assertEqual(app.state.pool.pick(None, None)[0], first[-1]["article_id"])   # 시작 때 읽음
                await until(lambda: source.calls >= 2)
                await until(lambda: app.state.pool.pick(None, None)[0] == second[-1]["article_id"])
        asyncio.run(run())

    def test_failure_keeps_old_snapshot_and_logs(self):
        first = articles("a")
        source = Source(first, OSError("gcs down"))
        app = state(source)

        async def run():
            with self.assertLogs("test.refresh", "ERROR") as logs:
                async with refresh.running(app, MagicMock(), LOG, candidates_s=0.02, registry_s=60):
                    await until(lambda: source.calls >= 3)
                    self.assertEqual(app.state.pool.pick(None, None), [a["article_id"] for a in reversed(first)])
            self.assertIn("후보 목록 다시 읽기 실패", "".join(logs.output))
        asyncio.run(run())

    def test_first_load_failure_retries_soon(self):
        """시작 때 못 읽어도 서버는 뜨고, 주기(candidates_s)가 아니라 retry_s 뒤에 다시 읽는다."""
        source = Source(OSError("gcs down"), articles("a"))
        app = state(source)

        async def run():
            with self.assertLogs("test.refresh", "ERROR"):
                async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60, retry_s=0.02):
                    with self.assertRaises(RuntimeError):
                        app.state.pool.pick(None, None)
                    await until(lambda: app.state.pool.loaded_at is not None)
        asyncio.run(run())

    def test_registry_reload_swaps_store(self):
        """새 store를 만들어 registry를 다 읽은 뒤 바꿔 끼운다. 실패하면 쓰던 store를 그대로 둔다."""
        old, new = MagicMock(name="old"), MagicMock(name="new")
        load_store = MagicMock(side_effect=[RuntimeError("gcs down"), new])
        app = state(Source(articles("a")), store=old)

        async def run():
            with self.assertLogs("test.refresh", "ERROR"):
                async with refresh.running(app, load_store, LOG, candidates_s=60, registry_s=0.02, retry_s=0.02):
                    old.get_feature_service.assert_called()             # 시작 때 registry를 미리 읽음
                    await until(lambda: load_store.call_count >= 1)
                    self.assertIs(app.state.store, old)                  # 첫 다시 읽기 실패: 그대로
                    await until(lambda: app.state.store is new)
                    new.get_feature_service.assert_called()             # 읽은 뒤에 바꿔 끼움
        asyncio.run(run())

    def test_registry_reload_opens_valkey_before_swap(self):
        """새 store로 Valkey를 1건 미리 읽은 뒤 바꿔 끼운다. 바꿔 끼운 뒤 첫 요청이 연결을 새로 열지 않는다."""
        old, new = MagicMock(name="old"), MagicMock(name="new")
        app = state(Source(articles("a")), store=old)
        seen = []
        new.get_online_features.side_effect = lambda **kw: seen.append(app.state.store) or MagicMock()

        async def run():
            async with refresh.running(app, MagicMock(return_value=new), LOG, candidates_s=60, registry_s=0.02):
                await until(lambda: app.state.store is new)
            self.assertIs(seen[0], old)                          # 미리 읽을 때는 아직 쓰던 store
            rows = new.get_online_features.call_args_list[0].kwargs["entity_rows"]
            self.assertEqual([(r["reader_id"], r["article_id"]) for r in rows],
                             [(refresh.WARMUP_READER, refresh.WARMUP_ARTICLE)])
            old.get_online_features.assert_called_once()        # 시작할 때 미리 연 1번뿐, 다시 읽기에서는 안 씀
        asyncio.run(run())

    def test_startup_opens_valkey_before_serving(self):
        """시작할 때 registry를 읽은 뒤 요청 전에 Valkey를 1건 미리 읽는다."""
        store = MagicMock(name="store")
        app = state(Source(articles("a")), store=store)

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60):
                store.get_online_features.assert_called_once()
                rows = store.get_online_features.call_args.kwargs["entity_rows"]
                self.assertEqual([(r["reader_id"], r["article_id"]) for r in rows],
                                 [(refresh.WARMUP_READER, refresh.WARMUP_ARTICLE)])
        asyncio.run(run())

    def test_startup_continues_if_valkey_warmup_fails(self):
        """Valkey 장애로 시작이 막히지 않는다. WARNING만 남기고 registry 상태는 성공이다."""
        store = MagicMock(name="store")
        store.get_online_features.side_effect = ConnectionError("valkey down")
        app = state(Source(articles("a")), store=store)

        async def run():
            with self.assertLogs("test.refresh", "WARNING") as logs:
                async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60):
                    self.assertIs(app.state.store, store)
                    self.assertEqual(app.state.refresh["registry"].failures, 0)
            self.assertIn("시작할 때 Valkey 연결을 미리 열지 못했다", "".join(logs.output))
        asyncio.run(run())

    def test_startup_valkey_warmup_is_bounded(self):
        """Valkey 연결이 응답 없이 걸려도 warmup_timeout_s초 뒤 요청을 받기 시작한다."""
        release = threading.Event()
        store = MagicMock(name="store")
        store.get_online_features.side_effect = lambda **_: release.wait(5)
        app = state(Source(articles("a")), store=store)

        async def run():
            started = time.monotonic()
            try:
                with self.assertLogs("test.refresh", "WARNING") as logs:
                    async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60,
                                               warmup_timeout_s=0.05):
                        self.assertLess(time.monotonic() - started, 1)
                        self.assertEqual(app.state.refresh["registry"].failures, 0)
            finally:
                release.set()   # 걸린 스레드를 풀어 asyncio.run이 끝나게 한다
            self.assertIn("0.05초 안에 열지 못했다", "".join(logs.output))
        asyncio.run(run())

    def test_registry_reload_swaps_even_if_valkey_warmup_fails(self):
        old, new = MagicMock(name="old"), MagicMock(name="new")
        new.get_online_features.side_effect = ConnectionError("valkey down")
        app = state(Source(articles("a")), store=old)

        async def run():
            with self.assertLogs("test.refresh", "WARNING") as logs:
                async with refresh.running(app, MagicMock(return_value=new), LOG, candidates_s=60, registry_s=0.02):
                    await until(lambda: app.state.store is new)
            self.assertIn("Valkey 연결을 미리 열지 못했다", "".join(logs.output))
            self.assertEqual(app.state.refresh["registry"].failures, 0)
        asyncio.run(run())

    def test_status_counts_consecutive_failures_and_logs_them(self):
        """다시 읽기가 계속 실패하면 연속 실패 수가 쌓이고 로그·상태에 나온다. 성공하면 0으로 돌아간다."""
        load_store = MagicMock(side_effect=[RuntimeError("gcs down")] * 3 + [MagicMock()] * 100)
        app = state(Source(articles("a")), store=MagicMock())

        async def run():
            with self.assertLogs("test.refresh", "ERROR") as logs:
                async with refresh.running(app, load_store, LOG, candidates_s=60, registry_s=0.02, retry_s=0.02):
                    status = app.state.refresh["registry"]
                    started = status.last_success
                    self.assertIsNotNone(started)                # 시작 때 읽기 성공
                    await until(lambda: status.failures == 3)
                    snap = status.snapshot()
                    self.assertEqual(snap["consecutive_failures"], 3)
                    self.assertEqual(snap["interval_s"], 0.02)
                    self.assertGreaterEqual(snap["age_s"], 0)
                    await until(lambda: status.failures == 0 and status.last_success > started)
            out = "".join(logs.output)
            self.assertIn("Feast registry 다시 읽기 실패(연속 1번", out)
            self.assertIn("Feast registry 다시 읽기 실패(연속 3번", out)
            self.assertEqual(logs.records[-1].consecutive_failures, 3)     # JSON 로그 field
            self.assertEqual(logs.records[-1].refresh_job, "Feast registry")
        asyncio.run(run())

    def test_status_snapshot_values(self):
        now = [1_000.0]
        status = refresh.Status(600, clock=lambda: now[0])
        self.assertEqual(status.snapshot(), {"last_success_at": None, "age_s": None, "consecutive_failures": 0,
                                             "interval_s": 600})
        status.succeeded()
        now[0] += 3600
        status.failed()
        status.failed()
        self.assertEqual(status.snapshot(), {"last_success_at": "1970-01-01T00:16:40+00:00", "age_s": 3600.0,
                                             "consecutive_failures": 2, "interval_s": 600})

    def test_article_cache_filled_before_serving_then_follows_candidates(self):
        """시작할 때 후보 기사 피처를 캐시에 채우고, 후보 목록이 바뀌면 백그라운드 작업이 새 목록으로 다시 채운다."""
        store, cache = MagicMock(name="store"), MagicMock(name="cache")
        app = state(Source(articles("a"), articles("b")), store=store, articles=cache)

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=0.03, registry_s=60, articles_s=0.02) as tasks:
                cache.refresh.assert_called_once_with(store, ids("a"))        # yield 전에 1번
                self.assertEqual(len(tasks), 3)
                self.assertEqual(app.state.refresh["article_features"].failures, 0)
                await until(lambda: cache.refresh.call_args.args == (store, ids("b")))
        asyncio.run(run())

    def test_article_cache_uses_swapped_store(self):
        """registry를 다시 읽어 store가 바뀌면 캐시 채우기도 새 store로 읽는다."""
        old, new, cache = MagicMock(name="old"), MagicMock(name="new"), MagicMock(name="cache")
        app = state(Source(articles("a")), store=old, articles=cache)

        async def run():
            async with refresh.running(app, MagicMock(return_value=new), LOG, candidates_s=60, registry_s=0.02,
                                       articles_s=0.02):
                await until(lambda: cache.refresh.call_args.args[0] is new)
        asyncio.run(run())

    def test_startup_continues_if_article_cache_fails_and_retries(self):
        """캐시를 못 채워도 서버는 뜬다(요청이 Feast로 읽는다). retry_s초 뒤 다시 채우고 실패 수를 센다."""
        cache = MagicMock(name="cache")
        cache.refresh.side_effect = [ConnectionError("valkey down"), ConnectionError("valkey down"), 5000]
        app = state(Source(articles("a")), store=MagicMock(), articles=cache)

        async def run():
            with self.assertLogs("test.refresh", "WARNING") as logs:
                async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60, articles_s=60,
                                           retry_s=0.02):
                    status = app.state.refresh["article_features"]
                    self.assertEqual((status.failures, status.last_success), (1, None))
                    await until(lambda: status.last_success is not None)
                    self.assertEqual((status.failures, cache.refresh.call_count), (0, 3))
            self.assertIn("시작할 때 기사 피처 캐시를 채우지 못했다", logs.output[0])
            self.assertIn("기사 피처 캐시 다시 읽기 실패(연속 2번", "".join(logs.output))
        asyncio.run(run())

    def test_skipped_article_refresh_is_not_counted_as_success(self):
        """다른 스레드가 채우는 중이라 건너뛴 주기 작업은 성공으로 세지 않고(last_success 그대로), 실패로도 세지 않는다."""
        cache = MagicMock(name="cache")
        cache.refresh.return_value = None                                  # ArticleCache.refresh: 건너뜀
        app = state(Source(articles("a")), store=MagicMock(), articles=cache)

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60, articles_s=0.02,
                                       retry_s=0.02):
                status = app.state.refresh["article_features"]
                await until(lambda: cache.refresh.call_count >= 3)
                self.assertEqual((status.failures, status.last_success), (1, None))   # 시작 때 1번 실패로만 센다
        asyncio.run(run())

    def test_startup_article_cache_fill_is_bounded(self):
        """캐시 채우기가 걸려도 articles_warmup_timeout_s초 뒤 요청을 받기 시작한다."""
        release = threading.Event()
        cache = MagicMock(name="cache")
        cache.refresh.side_effect = lambda *_: release.wait(5)
        app = state(Source(articles("a")), store=MagicMock(), articles=cache)

        async def run():
            started = time.monotonic()
            try:
                with self.assertLogs("test.refresh", "WARNING"):
                    async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60, articles_s=60,
                                               articles_warmup_timeout_s=0.05):
                        self.assertLess(time.monotonic() - started, 1)
            finally:
                release.set()
        asyncio.run(run())

    def test_article_cache_not_filled_if_valkey_warmup_fails(self):
        """Valkey 연결을 못 열었으면 시작할 때 캐시를 채우려고 기다리지 않는다. 백그라운드 작업이 채운다."""
        store, cache = MagicMock(name="store"), MagicMock(name="cache")
        store.get_online_features.side_effect = ConnectionError("valkey down")
        app = state(Source(articles("a")), store=store, articles=cache)

        async def run():
            with self.assertLogs("test.refresh", "WARNING"):
                async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60, articles_s=60,
                                           retry_s=0.02):
                    cache.refresh.assert_not_called()
                    await until(lambda: cache.refresh.call_count >= 1)
        asyncio.run(run())

    def test_no_article_cache_means_no_job(self):
        """FEATURE_CACHE=0(app.state.articles가 None)이면 작업은 후보 목록·registry 2개뿐이다."""
        app = state(Source(articles("a")), store=MagicMock())

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=60, registry_s=60) as tasks:
                self.assertEqual(len(tasks), 2)
                self.assertEqual(set(app.state.refresh), {"candidates", "registry"})
        asyncio.run(run())

    def test_shutdown_cancels_tasks(self):
        app = state(Source(articles("a")), store=MagicMock())

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=0.02, registry_s=0.02) as tasks:
                self.assertTrue(all(not t.done() for t in tasks))
            self.assertTrue(all(t.cancelled() for t in tasks))
            return tasks
        asyncio.run(run())

    def test_slow_gcs_does_not_block_requests(self):
        """GCS가 0.3초 걸려도 그사이 요청(pick)은 바로 끝난다. 읽기는 이벤트 루프 밖 스레드에서 돈다."""
        slow_calls = []

        def slow(_path):
            slow_calls.append(time.monotonic())
            if len(slow_calls) > 1:
                time.sleep(0.3)
            return json.dumps({"articles": articles("a")})
        app = state(slow)

        async def run():
            async with refresh.running(app, MagicMock(), LOG, candidates_s=0.01, registry_s=60):
                await until(lambda: len(slow_calls) >= 2)        # 느린 다시 읽기가 도는 중
                started = time.monotonic()
                await asyncio.sleep(0)                           # 이벤트 루프가 막히지 않았다
                self.assertEqual(len(app.state.pool.pick(None, None)), 3)
                self.assertLess(time.monotonic() - started, 0.05)
        asyncio.run(run())


class RequestPath(unittest.TestCase):
    def test_fetch_online_uses_cached_registry(self):
        """Feast get_feature_service 기본값(allow_cache=False)은 부를 때마다 registry 파일(GCS)을 새로 받는다."""
        from serving.features import SERVICE, fetch_online
        store = MagicMock()
        store.get_online_features.return_value.to_df.return_value = MagicMock()
        fetch_online(store, "r", ["news-" + "0" * 32], datetime.now(timezone.utc))
        store.get_feature_service.assert_called_once_with(SERVICE, allow_cache=True)


class Lifespan(unittest.TestCase):
    def test_lifespan_reads_candidates_and_registry_once_at_start(self):
        """lifespan이 요청을 받기 전에 후보 목록과 registry를 한 번 읽는다."""
        store, cache = MagicMock(), MagicMock()
        model = MagicMock(version="v")
        source = Source(articles("a"))
        self.addCleanup(gc.unfreeze)
        gc.unfreeze()

        async def start():
            with ExitStack() as stack:
                stack.enter_context(patch.object(A, "load_store", return_value=store))
                stack.enter_context(patch.object(A, "ArticleCache", return_value=cache))
                stack.enter_context(patch.object(A, "CandidatePool", lambda: R.CandidatePool("x", reader=source)))
                # 모델 읽기: 지금은 serving/model.py Model, A/B(#85) 뒤에는 serving/ab.py load_router
                for name in ("Model", "load_router"):
                    if hasattr(A, name):
                        stack.enter_context(patch.object(A, name, return_value=model))
                async with A.lifespan(A.app):
                    self.assertTrue(A.app.state.ready)
                    self.assertEqual(source.calls, 1)
                    # registry 미리 읽기 1번 + Valkey 미리 열기(fetch_online) 1번. 둘 다 캐시를 쓴다
                    self.assertEqual(store.get_feature_service.call_count, 2)
                    for c in store.get_feature_service.call_args_list:
                        self.assertEqual(c.kwargs, {"allow_cache": True})
                    store.get_online_features.assert_called_once()
                    # 기사 피처 캐시도 요청을 받기 전에 한 번 채운다
                    self.assertIs(A.app.state.articles, cache)
                    cache.refresh.assert_called_once_with(store, ids("a"))
                    self.assertIn("article_features", A.model_version()["refresh"])
                    # 시작하며 만든 객체를 GC 검사 대상에서 뺐다(gc.freeze). 요청 중 전체 GC가 이 객체들을 훑지 않는다
                    self.assertGreater(gc.get_freeze_count(), 0)
        asyncio.run(start())

    def test_feature_cache_can_be_turned_off(self):
        """FEATURE_CACHE=0이면 캐시를 만들지 않고 /v1/recommend가 Feast로 모두 읽는다."""
        async def start():
            with ExitStack() as stack:
                stack.enter_context(patch.dict("os.environ", {"FEATURE_CACHE": "0"}))
                stack.enter_context(patch.object(A, "load_store", return_value=MagicMock()))
                stack.enter_context(patch.object(A, "CandidatePool", lambda: R.CandidatePool("x", reader=Source(articles("a")))))
                for name in ("Model", "load_router"):
                    if hasattr(A, name):
                        stack.enter_context(patch.object(A, name, return_value=MagicMock(version="v")))
                async with A.lifespan(A.app):
                    self.assertIsNone(A.app.state.articles)
                    self.assertEqual(set(A.app.state.refresh), {"candidates", "registry"})
        asyncio.run(start())

    def test_readyz_waits_for_first_candidates(self):
        """후보 목록 첫 읽기가 실패하면 /readyz는 503이다. 백그라운드 다시 읽기가 성공하면 200이 된다."""
        from functools import partial
        from fastapi import HTTPException
        source = Source(OSError("gcs down"), articles("a"))
        model = MagicMock(version="v")                       # #85 뒤에는 load_router가 돌려주는 Router 자리
        model.versions.return_value = {"control": "v"}

        async def start():
            with ExitStack() as stack:
                stack.enter_context(patch.object(A, "load_store", return_value=MagicMock()))
                stack.enter_context(patch.object(A, "CandidatePool", lambda: R.CandidatePool("x", reader=source)))
                stack.enter_context(patch.object(A, "running", partial(refresh.running, retry_s=0.02)))
                for name in ("Model", "load_router"):
                    if hasattr(A, name):
                        stack.enter_context(patch.object(A, name, return_value=model))
                stack.enter_context(self.assertLogs("uvicorn.error", "ERROR"))
                async with A.lifespan(A.app):
                    self.assertTrue(A.app.state.ready)               # 모델·registry는 읽었다
                    with self.assertRaises(HTTPException) as caught:
                        A.readyz()
                    self.assertEqual((caught.exception.status_code, caught.exception.detail), (503, "not ready"))
                    await until(lambda: A.app.state.pool.loaded_at is not None)
                    self.assertEqual(A.readyz(), {"status": "ready", "model_versions": {"control": "v"}})
                    info = A.model_version()
                    self.assertEqual(info["refresh"]["candidates"]["consecutive_failures"], 0)
                    self.assertIsNotNone(info["refresh"]["registry"]["last_success_at"])
        asyncio.run(start())

    def test_load_store_sets_registry_ttl_zero(self):
        """운영 yaml(feature_store.gcp.yaml)은 그대로 두고 서빙 store만 0으로 바꾼다. FeatureStore는 registry를 늦게 읽어
        여기서 GCS를 부르지 않는다."""
        env = {"FEAST_FS_YAML": "feature_store.gcp.yaml", "FEAST_REGISTRY_PATH": "gs://bucket/feast/registry.pb",
               "GCP_PROJECT_ID": "p", "FEAST_BQ_TEMP_DATASET": "d", "VALKEY_HOST": "localhost"}
        with patch.dict("os.environ", env):
            store = A.load_store()
        self.assertEqual(store.config.registry.path, "gs://bucket/feast/registry.pb")
        self.assertEqual(store.config.registry.cache_ttl_seconds, 0)
        yaml = (A.ROOT / "features/feast/feature_repo/feature_store.gcp.yaml").read_text()
        self.assertNotIn("cache_ttl", yaml)          # Airflow materialize·학습은 Feast 기본값 그대로
        self.assertTrue(store.config.registry.serve_features_while_materializing)
        self.assertNotIn("serve_features_while_materializing", yaml)

    def test_serves_while_materializing(self):
        """registry에 MATERIALIZING으로 적힌 feature view도 서빙 설정이면 조회 대상이 된다. Feast 기본값이면 ValueError(#106 현상)."""
        import tempfile
        from datetime import timedelta
        from feast import Entity, FeatureView, Field, FileSource
        from feast.feature_view import FeatureViewState
        from feast.infra.registry.registry import Registry
        from feast.types import Float32
        from feast.utils import _get_feature_views_to_use

        env = {"FEAST_FS_YAML": "feature_store.gcp.yaml", "FEAST_REGISTRY_PATH": "gs://bucket/feast/registry.pb",
               "GCP_PROJECT_ID": "p", "FEAST_BQ_TEMP_DATASET": "d", "VALKEY_HOST": "localhost"}
        with patch.dict("os.environ", env):
            serving = A.load_store().config.registry
        reader = Entity(name="reader", join_keys=["reader_id"])
        view = FeatureView(name="reader_profile", entities=[reader], ttl=timedelta(days=1),
                           schema=[Field(name="x", dtype=Float32)],
                           source=FileSource(path="x.parquet", timestamp_field="ts"))
        with tempfile.TemporaryDirectory() as tmp:
            for name, config in (("serving", serving), ("default", type(serving)())):
                config = config.model_copy(update={"path": f"{tmp}/{name}.pb"})
                registry = Registry("news_rec", config, tmp)
                registry.apply_entity(reader, "news_rec")
                registry.apply_feature_view(view, "news_rec")
                stored = registry.get_feature_view("reader_profile", "news_rec")
                stored.state = FeatureViewState.MATERIALIZING
                registry.apply_feature_view(stored, "news_rec")
                with self.subTest(name):
                    if name == "serving":
                        views, _ = _get_feature_views_to_use(registry, "news_rec", ["reader_profile:x"])
                        self.assertEqual([v.name for v in views], ["reader_profile"])
                    else:
                        with self.assertRaisesRegex(ValueError, "MATERIALIZING"):
                            _get_feature_views_to_use(registry, "news_rec", ["reader_profile:x"])


if __name__ == "__main__":
    unittest.main()
