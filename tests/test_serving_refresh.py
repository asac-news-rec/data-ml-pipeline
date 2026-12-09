"""요청 밖 주기 갱신(serving/refresh.py): 후보 목록·Feast registry를 백그라운드에서 다시 읽고, 요청은 GCS를 부르지 않는다."""
import asyncio
import json
import logging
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


def state(source, store=None) -> SimpleNamespace:
    return SimpleNamespace(state=SimpleNamespace(pool=R.CandidatePool("x", reader=source), store=store))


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
                    old.get_feature_service.assert_called_once()        # 시작 때 registry를 미리 읽음
                    await until(lambda: load_store.call_count >= 1)
                    self.assertIs(app.state.store, old)                  # 첫 다시 읽기 실패: 그대로
                    await until(lambda: app.state.store is new)
                    new.get_feature_service.assert_called_once()        # 읽은 뒤에 바꿔 끼움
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
        store = MagicMock()
        model = MagicMock(version="v")
        source = Source(articles("a"))

        async def start():
            with ExitStack() as stack:
                stack.enter_context(patch.object(A, "load_store", return_value=store))
                stack.enter_context(patch.object(A, "CandidatePool", lambda: R.CandidatePool("x", reader=source)))
                # 모델 읽기: 지금은 serving/model.py Model, A/B(#85) 뒤에는 serving/ab.py load_router
                for name in ("Model", "load_router"):
                    if hasattr(A, name):
                        stack.enter_context(patch.object(A, name, return_value=model))
                async with A.lifespan(A.app):
                    self.assertTrue(A.app.state.ready)
                    self.assertEqual(source.calls, 1)
                    store.get_feature_service.assert_called_once()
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


if __name__ == "__main__":
    unittest.main()
