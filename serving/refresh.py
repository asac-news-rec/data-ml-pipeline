"""요청 밖에서 도는 주기 갱신: 후보 목록(GCS candidates.json), Feast registry(GCS registry.pb), 기사 피처 캐시(Valkey).

요청은 app.state.pool·app.state.store·app.state.articles에 지금 들어 있는 것만 읽고 GCS를 부르지 않는다.
GCS 읽기는 asyncio.to_thread로 이벤트 루프 밖 스레드에서 한다. 실패하면 이전 것을 계속 쓰고
RETRY_S초 뒤에 다시 해 본다. 서버가 끝나면 작업을 취소한다.
작업마다 마지막 성공 시각과 연속 실패 수를 app.state.refresh에 두고 /v1/model이 보여 준다.
"""
import asyncio
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Callable

from .features import SERVICE, fetch_online
from .recommend import REFRESH_S as CANDIDATES_REFRESH_S

REGISTRY_REFRESH_S = int(os.environ.get("FEAST_REGISTRY_REFRESH_S", "600"))
# 기사 피처 캐시(serving/features.py ArticleCache)에 새 후보 기사를 채우는 주기(초). 후보 목록 주기(300)보다 짧게 둔다.
ARTICLES_REFRESH_S = int(os.environ.get("ARTICLE_FEATURES_REFRESH_S", "60"))
RETRY_S = int(os.environ.get("REFRESH_RETRY_S", "30"))
# 시작할 때 Valkey 연결을 미리 여는 데 기다리는 상한(초). feature_store.gcp.yaml의 connection_string에는
# socket_connect_timeout이 없어, 패킷이 응답 없이 버려지면 OS TCP 연결 시간 초과(Linux 약 2분)까지 기다린다.
# lifespan의 yield 전이라 그동안 /healthz도 응답하지 않으므로 liveness(30초 뒤부터 20초 간격 3번)보다 짧게 둔다.
WARMUP_TIMEOUT_S = float(os.environ.get("VALKEY_WARMUP_TIMEOUT_S", "5"))
# 시작할 때 기사 피처 캐시를 채우는 데 기다리는 상한(초). 후보 5,000건을 읽는 데 로컬 1초쯤 든다.
# 이것도 yield 전이라 liveness보다 짧게 둔다. 넘으면 띄우고, 채우기는 스레드에서 이어진다.
ARTICLES_WARMUP_TIMEOUT_S = float(os.environ.get("ARTICLE_FEATURES_WARMUP_TIMEOUT_S", "15"))
# Valkey 연결을 미리 열 때 읽는 키. 없는 독자·기사라 피처는 비어 오고, 연결과 조회 경로만 한 번 탄다.
WARMUP_READER = "warmup"
WARMUP_ARTICLE = "news-" + "0" * 32


class Skipped(Exception):
    """job이 다른 스레드가 이미 돌고 있어 아무것도 하지 않았다. 성공도 실패도 아니라 상태를 바꾸지 않는다."""


class Status:
    """주기 갱신 작업 하나의 상태. 실패 로그와 /v1/model에 넣어 오래된 후보 목록·registry를 쓰는지 알아챈다."""

    def __init__(self, interval_s: float, clock: Callable[[], float] = time.time):
        self.interval_s = interval_s
        self.clock = clock
        self.last_success: float | None = None   # 마지막 성공 시각(epoch 초)
        self.failures = 0                         # 연속 실패 수. 성공하면 0으로 돌아간다

    def succeeded(self) -> None:
        self.last_success, self.failures = self.clock(), 0

    def failed(self) -> None:
        self.failures += 1

    def age_s(self) -> float | None:
        return None if self.last_success is None else round(self.clock() - self.last_success, 1)

    def snapshot(self) -> dict:
        at = None if self.last_success is None else datetime.fromtimestamp(self.last_success, timezone.utc).isoformat()
        return {"last_success_at": at, "age_s": self.age_s(), "consecutive_failures": self.failures,
                "interval_s": self.interval_s}


def log_failure(logger, name: str, status: Status) -> None:
    """ERROR로 남긴다. extra는 JSON 로그(#89)에서 field가 되어 Cloud Logging에서 거를 수 있다."""
    logger.exception("%s 다시 읽기 실패(연속 %d번, 마지막 성공 %s초 전). 이전 것을 계속 쓴다",
                     name, status.failures, status.age_s(),
                     extra={"refresh_job": name, "consecutive_failures": status.failures,
                            "last_success_age_s": status.age_s()})


async def every(interval_s: float, job: Callable[[], None], name: str, logger, retry_s: float = RETRY_S,
                first_wait_s: float | None = None, status: Status | None = None) -> None:
    """interval_s초마다 job을 스레드에서 돌린다. 실패하면 retry_s초 뒤에 다시 한다."""
    status = status or Status(interval_s)
    wait = interval_s if first_wait_s is None else first_wait_s
    while True:
        await asyncio.sleep(wait)
        try:
            await asyncio.to_thread(job)
            status.succeeded()
            wait = interval_s
        except Skipped:
            logger.info("%s 다시 읽기를 건너뛴다: 이전 작업이 아직 돌고 있다", name)
            wait = min(retry_s, interval_s)
        except Exception:
            status.failed()
            log_failure(logger, name, status)
            wait = min(retry_s, interval_s)


def warm_store(store) -> None:
    """registry를 GCS에서 받아 캐시에 둔다. FeatureStore는 registry를 처음 쓸 때 받으므로 요청 전에 미리 부른다."""
    store.get_feature_service(SERVICE, allow_cache=True)


def warm_online(store) -> None:
    """Valkey 클라이언트를 만들고 연결을 연다. Feast 0.68 RedisOnlineStore는 클라이언트를 처음 읽을 때 만든다.

    요청과 같은 fetch_online을 1건 불러 클라이언트 생성·연결·on-demand 변환을 요청 전에 한 번 거친다."""
    fetch_online(store, WARMUP_READER, [WARMUP_ARTICLE], datetime.now(timezone.utc))


@asynccontextmanager
async def running(app, load_store: Callable, logger, candidates_s: float = CANDIDATES_REFRESH_S,
                  registry_s: float = REGISTRY_REFRESH_S, retry_s: float = RETRY_S,
                  warmup_timeout_s: float = WARMUP_TIMEOUT_S, articles_s: float = ARTICLES_REFRESH_S,
                  articles_warmup_timeout_s: float = ARTICLES_WARMUP_TIMEOUT_S):
    """시작할 때 후보 목록과 registry를 한 번 읽고 Valkey 연결을 미리 연 뒤, 서버가 도는 동안 주기 갱신 작업을 띄운다."""
    candidates, registry = Status(candidates_s), Status(registry_s)
    app.state.refresh = {"candidates": candidates, "registry": registry}
    cache = getattr(app.state, "articles", None)   # 없으면 기사 피처 캐시를 쓰지 않는다(FEATURE_CACHE=0)
    articles = Status(articles_s)
    articles_first_wait_s = min(retry_s, articles_s)   # 시작할 때 못 채우면 곧 다시 채운다
    connected = False

    def refresh_articles() -> None:
        # 후보 목록의 기사 피처를 Valkey에서 읽어 캐시에 채운다. 후보 목록을 못 읽었으면 채울 것이 없다.
        if cache.refresh(app.state.store, [article["article_id"] for article in app.state.pool.articles]) is None:
            raise Skipped

    first_wait_s = candidates_s
    try:
        await asyncio.to_thread(app.state.pool.load)
        candidates.succeeded()
    except Exception:
        candidates.failed()
        first_wait_s = min(retry_s, candidates_s)
        # 서버는 띄우되 /readyz는 후보 목록을 처음 읽을 때까지 503이다(serving/app.py readyz).
        # 롤링 배포 중이면 쿠버네티스가 이 Pod로 트래픽을 보내지 않고 이전 Pod가 계속 받는다.
        logger.exception("후보 목록 첫 읽기 실패. %s초마다 다시 읽고 그때까지 /readyz는 503이다", first_wait_s)
    if app.state.store is not None:
        try:
            await asyncio.to_thread(warm_store, app.state.store)
            registry.succeeded()
        except Exception:
            # registry가 없으면 점수를 낼 수 없다. lifespan 밖으로 내보내 프로세스를 끝내고 재시작에 맡긴다.
            logger.exception("Feast registry 첫 읽기 실패")
            raise
        try:
            # lifespan의 yield 전이라 첫 요청 전에 Valkey 연결을 연다. 안 하면 첫 /v1/recommend가 연결을 연다.
            # warmup_timeout_s초가 지나면 기다리지 않고 띄운다. 스레드는 연결 시간 초과까지 계속 돌다가 끝난다.
            await asyncio.wait_for(asyncio.to_thread(warm_online, app.state.store), warmup_timeout_s)
            connected = True
        except TimeoutError:
            logger.warning("시작할 때 Valkey 연결을 %s초 안에 열지 못했다. 기다리지 않고 띄운다", warmup_timeout_s)
        except Exception:
            # Valkey 장애로 시작을 막지 않는다. 요청이 들어오면 그때 연결을 다시 시도한다.
            logger.warning("시작할 때 Valkey 연결을 미리 열지 못했다. 그대로 띄운다", exc_info=True)
    if cache is not None and connected:
        try:
            # 첫 요청 전에 기사 피처 캐시를 채운다. 못 채워도 띄운다: 캐시에 없는 기사는 요청이 Feast로 읽어 값은 같고 느릴 뿐이다.
            # articles_warmup_timeout_s초가 지나면 기다리지 않는다. 스레드는 계속 돌아 끝나면 캐시를 채운다.
            await asyncio.wait_for(asyncio.to_thread(refresh_articles), articles_warmup_timeout_s)
            articles.succeeded()
            articles_first_wait_s = articles_s
        except Exception:
            articles.failed()
            logger.warning("시작할 때 기사 피처 캐시를 채우지 못했다. %s초 뒤 다시 채운다", articles_first_wait_s, exc_info=True)

    def reload_store() -> None:
        # 쓰던 store의 refresh_registry()는 registry 잠금을 잡은 채 GCS를 읽어 그동안 요청이 기다린다.
        # 새 store를 만들어 registry를 다 읽은 뒤 한 번에 바꿔 끼운다.
        store = load_store()
        warm_store(store)
        try:
            # 바꿔 끼운 뒤 첫 요청이 Valkey 연결을 새로 열지 않게 미리 연다.
            warm_online(store)
        except Exception:
            # registry는 새로 읽었으니 그대로 바꿔 끼운다. Valkey가 안 되면 쓰던 store도 같은 Valkey라 똑같이 실패한다.
            logger.warning("새 Feast store의 Valkey 연결을 미리 열지 못했다. 그대로 바꿔 끼운다", exc_info=True)
        # 쓰던 store의 Valkey 연결은 닫지 않는다. 바꿔 끼우는 순간 쓰던 store로 처리 중인 요청이 있을 수 있고,
        # Feast 0.68 RedisOnlineStore는 동기 클라이언트를 닫는 API가 없다(FeatureStore.close는 아무것도 안 한다).
        # 마지막 요청이 끝나 쓰던 store가 수거되면 redis-py Connection.__del__이 연결을 닫는다.
        app.state.store = store

    tasks = [
        asyncio.create_task(every(candidates_s, app.state.pool.load, "후보 목록", logger, retry_s, first_wait_s,
                                  candidates)),
        asyncio.create_task(every(registry_s, reload_store, "Feast registry", logger, retry_s, status=registry)),
    ]
    if cache is not None and app.state.store is not None:
        app.state.refresh["article_features"] = articles
        tasks.append(asyncio.create_task(every(articles_s, refresh_articles, "기사 피처 캐시", logger, retry_s,
                                               articles_first_wait_s, articles)))
    try:
        yield tasks
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
