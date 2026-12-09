"""요청 밖에서 도는 주기 갱신: 후보 목록(GCS candidates.json)과 Feast registry(GCS registry.pb).

요청은 app.state.pool·app.state.store에 지금 들어 있는 것만 읽고 GCS를 부르지 않는다.
GCS 읽기는 asyncio.to_thread로 이벤트 루프 밖 스레드에서 한다. 실패하면 이전 것을 계속 쓰고
RETRY_S초 뒤에 다시 해 본다. 서버가 끝나면 작업을 취소한다.
"""
import asyncio
import os
from contextlib import asynccontextmanager
from typing import Callable

from .features import SERVICE
from .recommend import REFRESH_S as CANDIDATES_REFRESH_S

REGISTRY_REFRESH_S = int(os.environ.get("FEAST_REGISTRY_REFRESH_S", "600"))
RETRY_S = int(os.environ.get("REFRESH_RETRY_S", "30"))


async def every(interval_s: float, job: Callable[[], None], name: str, logger, retry_s: float = RETRY_S,
                first_wait_s: float | None = None) -> None:
    """interval_s초마다 job을 스레드에서 돌린다. 실패하면 retry_s초 뒤에 다시 한다."""
    wait = interval_s if first_wait_s is None else first_wait_s
    while True:
        await asyncio.sleep(wait)
        try:
            await asyncio.to_thread(job)
            wait = interval_s
        except Exception:
            logger.exception("%s 다시 읽기 실패. 이전 것을 계속 쓴다", name)
            wait = min(retry_s, interval_s)


def warm_store(store) -> None:
    """registry를 GCS에서 받아 캐시에 둔다. FeatureStore는 registry를 처음 쓸 때 받으므로 요청 전에 미리 부른다."""
    store.get_feature_service(SERVICE, allow_cache=True)


@asynccontextmanager
async def running(app, load_store: Callable, logger, candidates_s: float = CANDIDATES_REFRESH_S,
                  registry_s: float = REGISTRY_REFRESH_S, retry_s: float = RETRY_S):
    """시작할 때 후보 목록과 registry를 한 번 읽고, 서버가 도는 동안 주기 갱신 작업 2개를 띄운다."""
    first_wait_s = candidates_s
    try:
        await asyncio.to_thread(app.state.pool.load)
    except Exception:
        first_wait_s = min(retry_s, candidates_s)
        # 후보 목록이 없어도 /v1/rank는 쓸 수 있으니 서버는 띄운다. 읽기 전까지 /v1/recommend는 503이다.
        logger.exception("후보 목록 첫 읽기 실패. %s초 뒤 다시 읽는다", first_wait_s)
    if app.state.store is not None:
        try:
            await asyncio.to_thread(warm_store, app.state.store)
        except Exception:
            # registry가 없으면 점수를 낼 수 없다. lifespan 밖으로 내보내 프로세스를 끝내고 재시작에 맡긴다.
            logger.exception("Feast registry 첫 읽기 실패")
            raise

    def reload_store() -> None:
        # 쓰던 store의 refresh_registry()는 registry 잠금을 잡은 채 GCS를 읽어 그동안 요청이 기다린다.
        # 새 store를 만들어 registry를 다 읽은 뒤 한 번에 바꿔 끼운다.
        store = load_store()
        warm_store(store)
        app.state.store = store

    tasks = [
        asyncio.create_task(every(candidates_s, app.state.pool.load, "후보 목록", logger, retry_s, first_wait_s)),
        asyncio.create_task(every(registry_s, reload_store, "Feast registry", logger, retry_s)),
    ]
    try:
        yield tasks
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
