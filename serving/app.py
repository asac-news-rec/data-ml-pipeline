"""추천 서버. 뉴스 WAS의 POST /v1/recommend에 추천 순서의 기사 ID·점수를 돌려준다.

/v1/rank(후보를 받아 점수만 매기기)는 내부 확인용으로 남긴다."""
import gc
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Body, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from feast import FeatureStore
from feast.repo_config import load_repo_config
from pydantic import BaseModel, Field, field_validator

from . import examples
from .features import ARTICLE_ID, ArticleCache, cached_matrix, fetch_online, missing_flags, to_matrix
from .ab import load_router
from .model import check_scores
from .recommend import (CandidatePool, CursorError, decode_cursor, load_ranking, make_lists, page,
                        save_ranking)
from .refresh import running

ROOT = Path(__file__).resolve().parents[1]
# /v1/recommend가 Feast 요청 값 exposure_request.position에 넣는 값. 지금 열 모델은 position을 피처로 쓰지 않는다(11/29 멘토링).
# 옛 모델(position 열을 넣어 학습한 pctr·pctr_xgb 버전)은 serving/matrix.py LEGACY_FILL로 같은 값(1)을 채워 읽는다.
# 응답·반환 기록의 position은 점수로 정렬한 뒤의 순번이다.
SCORE_POSITION = 1
logger = logging.getLogger("uvicorn.error")
Reason = Literal["READER_FEATURES_NOT_FOUND", "ARTICLE_FEATURES_NOT_FOUND", "UNKNOWN_ARTICLE"]


class Context(BaseModel):
    request_time: datetime = Field(description=(
        "WAS가 피드 요청을 받은 시각. 시간대를 꼭 붙인다(예: +09:00, Z). 기사 나이·시간대 피처의 기준이다. "
        "반환 기록의 served_at과 같은 값을 넣는다."))
    device: str | None = Field(default=None, description=(
        "독자 기기: mobile, desktop, tablet 또는 null. 지금 모델은 쓰지 않으므로 생략해도 결과가 같다."))

    @field_validator("request_time")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("request_time에 시간대가 필요하다")
        return value


class RecommendRequest(BaseModel):
    reader_id: str = Field(title="독자 ID", min_length=1, description=(
        "독자 ID. WAS가 news_reader 쿠키에서 검증한 reader_id(UUID7 문자열)를 그대로 넣는다. "
        "이 값으로 독자 피처를 찾는다. 처음 보는 독자도 200을 돌려준다."))
    category: str | None = Field(title="대분류", default=None, min_length=1, description=(
        "대분류. 독자가 화면에서 고른 값을 그대로 넣는다(CAT001 category_list의 값, 예: 정치). "
        "\"전체\"면 생략하거나 null. 이 대분류 기사만 추천한다."))
    subcategory: str | None = Field(title="소분류", default=None, min_length=1, description=(
        "소분류. 독자가 고른 값을 그대로 넣는다(CAT002 sub_category_list의 값, 예: 북한). "
        "\"전체\"면 생략하거나 null. category와 같이 오면 둘 다 맞는 기사만 추천한다."))
    size: int = Field(title="받을 개수", default=20, ge=1, le=50, description=(
        "이번에 받을 기사 수. 1~50, 기본 20. 응답 items는 최대 size개만 온다(size=20이면 최대 20개). "
        "다음 조회는 이번에 실제로 받은 기사 바로 다음부터 이어진다."))
    cursor: str | None = Field(title="다음 페이지 위치", default=None, min_length=1, description=(
        "다음 페이지 위치. 첫 조회는 생략하거나 null. 다음 조회는 직전 응답의 next_cursor를 그대로 넣는다. "
        "WAS는 값을 해석하거나 바꾸지 않는다. 첫 조회와 같은 reader_id·category·subcategory로 보내야 한다."))
    request_id: str | None = Field(title="피드 요청 ID", default=None, description=(
        "선택. WAS의 피드 request_id. 넣으면 추천 서버 로그에 남아 반환 기록과 대조할 수 있다. 결과에는 영향이 없다."))


class RecommendItem(BaseModel):
    article_id: str = Field(title="기사 ID", description="기사 ID(news_articles.id). WAS는 이 ID로 기사 정보를 DB에서 가져온다.")
    score: float = Field(title="추천 점수", ge=0, le=1, description=(
        "이 독자가 이 기사를 열 확률 예측값(0~1). 반환 기록(news_impressions)의 score에 그대로 저장한다."))
    position: int = Field(title="누적 추천 순서", ge=1, description=(
        "누적 추천 순서. 첫 페이지는 1부터, 다음 페이지는 이어서 21, 22 …. "
        "반환 기록의 position에 그대로 쓸 수 있다. items 배열은 이 순서대로 정렬돼 있다."))


class RecommendResponse(BaseModel):
    model_version: str = Field(title="모델 버전", description=(
        "점수를 낸 모델 버전. 반환 기록의 model_version에 그대로 저장한다. 다음 페이지도 첫 조회와 같은 값이다."))
    ab_arm: str | None = Field(title="A/B arm", description=(
        "이 독자가 들어간 A/B 테스트 arm(serving/ab.yaml의 name, 예: control, treatment). reader_id로 고정된다. "
        "다음 페이지는 첫 조회 때의 arm이다. null이면 실험 미참여다. 실험이 꺼진 동안(MODEL_URI 버전 고정 롤백 중이거나, "
        "treatment 모델이 없거나 못 읽거나 control과 같은 버전이라 모든 독자가 control 모델로 점수를 받을 때)과 "
        "A/B 배포 전에 만든 목록의 다음 페이지가 null이다. arm별 집계에서 null은 뺀다. 모델별 집계는 model_version으로 한다."))
    items: list[RecommendItem] = Field(title="추천 기사 목록", description=(
        "추천 순서대로 정렬한 기사. 최대 size개. 조건에 맞는 기사가 없으면 빈 배열. 이 순서대로 화면에 보여 준다."))
    next_cursor: str | None = Field(title="다음 페이지 위치", description=(
        "다음 페이지 위치. 이번 응답에서 실제로 돌려준 마지막 기사 바로 다음 위치다"
        "(예: size=20으로 1~20번을 받았으면 다음 조회는 21번부터). 다음 조회 때 cursor에 그대로 넣는다. "
        "더 줄 기사가 없으면 null."))


class RankRequest(BaseModel):
    request_id: str = Field(description=(
        "이번 피드 응답 번호. WAS가 만든 값을 그대로 돌려준다(로그 대조용). 반환 기록의 request_id와 같은 값을 넣는다."))
    reader_id: str = Field(description="익명 독자 ID(쿠키에서 검증한 reader_id). 독자 피처를 찾는 열쇠다.")
    candidates: list[str] = Field(min_length=1, max_length=200, description=(
        "점수를 매길 article_id 목록(news_articles.id, news- 뒤 16진수 32자). 1~200개, 권장 20~30개. "
        "중복 없이 넣는다. 지금 모델은 넣는 순서를 점수에 쓰지 않는다(노출 자리는 피처가 아니다). "
        "position 열을 넣어 학습한 옛 모델이 올라가 있는 동안만 이 순서(1부터)가 그 모델의 position 값이 된다."))
    context: Context = Field(description="요청 시점의 정보")
    top_k: int | None = Field(default=None, ge=1, description=(
        "점수 상위 몇 개를 돌려받을지. 1 이상, candidates 개수 이하. 생략하거나 null이면 점수를 낸 후보를 모두 돌려준다. "
        "순서만 바꾸려면 생략한다. 잘린 후보는 ranked·defaulted·unscored 어디에도 없다."))

    @field_validator("candidates")
    @classmethod
    def no_duplicates(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("candidates에 중복이 있다")
        return value


class RankedItem(BaseModel):
    article_id: str = Field(description="요청한 candidates 중 하나")
    pctr: float = Field(ge=0, le=1, description="이 독자가 이 기사를 열 확률 예측값(0~1). 반환 기록의 score에 넣는다.")
    rank: int = Field(ge=1, description="추천 순위. 1부터, pctr이 높은 순서")


class ReasonItem(BaseModel):
    article_id: str = Field(description="요청한 candidates 중 하나")
    reason: Reason = Field(description=(
        "READER_FEATURES_NOT_FOUND(독자 피처 없음), ARTICLE_FEATURES_NOT_FOUND(기사 임베딩 없음), "
        "UNKNOWN_ARTICLE(article_id 형식이 틀림)"))


class BadRequest(BaseModel):
    error: str = Field(description="틀린 이유")
    field: str = Field(description=(
        "틀린 필드(예: body.size). body.cursor면 커서가 만료됐거나 틀린 것이니 cursor 없이 첫 조회부터 다시 부른다."))


class Unavailable(BaseModel):
    detail: Literal["not ready", "inference failed"] = Field(description="고정 문구. 자세한 원인은 추론 서버 로그에만 남는다.")


class RankResponse(BaseModel):
    request_id: str = Field(description="요청의 request_id 그대로")
    model_version: str = Field(description="점수를 낸 모델 버전. 반환 기록의 model_version에 그대로 넣는다.")
    ab_arm: str | None = Field(description=(
        "이 독자가 들어간 A/B 테스트 arm(serving/ab.yaml의 name). reader_id로 고정된다. "
        "null이면 실험 미참여다(MODEL_URI 버전 고정 롤백 중이거나 treatment 모델이 없거나 못 읽었을 때). "
        "arm별 집계에서 null은 뺀다. 모델별 집계는 model_version으로 한다."))
    features_as_of: str = Field(description=(
        "피처 기준 시각. 지금은 임시로 request_time을 그대로 돌려준다. 실제 피처 시각이 될 때까지 DB에 저장하지 않는다(NULL)."))
    ranked: list[RankedItem] = Field(description="점수를 낸 기사. 이 배열 순서대로 화면에 보여 준다.")
    defaulted: list[ReasonItem] = Field(description=(
        "피처 일부가 없이 점수를 낸 기사. ranked에도 들어 있다. 오류가 아니며 순서를 바꿀 필요가 없다(기록용)."))
    unscored: list[ReasonItem] = Field(description=(
        "점수를 내지 못한 기사. ranked에 없다. ranked 뒤에 붙인다(score는 NULL)."))


def load_store() -> FeatureStore:
    repo = Path(os.environ.get("FEAST_REPO_PATH", ROOT / "features/feast/feature_repo"))
    fs_yaml = os.environ.get("FEAST_FS_YAML", "feature_store.gcp.yaml")
    config = load_repo_config(repo, repo / fs_yaml)
    # registry 캐시를 만료시키지 않는다(0 = 무기한). 만료되면 그 요청 안에서 GCS를 다시 읽는다(Feast 기본 600초).
    # 다시 읽기는 serving/refresh.py가 요청 밖에서 새 store로 바꿔 끼운다. yaml은 Airflow materialize·학습과 같이 쓰므로
    # 서빙에서만 여기서 바꾼다.
    config.registry.cache_ttl_seconds = 0
    # materialize(Airflow feast_materialize)는 도는 동안 registry의 feature view 상태를 MATERIALIZING으로 바꿔 둔다.
    # 그 registry를 읽은 서버는 기본값(false)이면 get_online_features가 ValueError를 내고 /v1/recommend가 503이 된다(#106).
    # true면 Valkey에 마지막으로 적재된 값을 그대로 돌려준다. registry를 다시 읽는 10분 동안 상태가 굳어 있을 수 있어서 꼭 필요하다.
    # Feast 0.68은 file registry에서 "typically has no effect" 경고를 내지만, 상태 검사(feast.utils._get_feature_views_to_use)는
    # registry 종류와 상관없이 이 값을 본다(tests/test_serving_refresh.py에서 확인).
    config.registry.serve_features_while_materializing = True
    return FeatureStore(repo_path=str(repo), config=config)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ready = False
    app.state.store = None
    app.state.router = None
    app.state.pool = CandidatePool()
    app.state.lists = make_lists()
    # 후보 기사의 온라인 피처를 메모리에 둔다(serving/features.py). FEATURE_CACHE=0이면 끄고 요청마다 Feast로 모두 읽는다.
    app.state.articles = ArticleCache() if os.environ.get("FEATURE_CACHE", "1") != "0" else None
    try:
        app.state.store = load_store()
        # arm마다 MLflow alias 모델을 읽는다(serving/ab.yaml). ab.yaml이 틀리거나 champion이 없으면 시작하지 않는다.
        app.state.router = load_router()
        app.state.ready = True
    except Exception:
        # 503만 내며 살아 있으면 /healthz가 200이라 쿠버네티스가 재시작하지 않는다.
        # 프로세스를 끝내 재시작에 맡긴다. 원인은 로그에만 남긴다.
        logger.exception("추론 서버 준비 실패")
        raise
    # 후보 목록·Feast registry는 요청 밖 백그라운드 작업이 다시 읽는다(serving/refresh.py). 종료 때 작업을 취소한다.
    async with running(app, load_store, logger):
        # 시작하며 만든 객체(라이브러리·registry·후보 목록·기사 피처 캐시)를 GC 검사 대상에서 뺀다.
        # 안 빼면 전체 GC(2세대)가 돌 때마다 이 객체들을 다 훑어 그 요청이 100ms 넘게 멈춘다(로컬 측정, serving/README.md).
        gc.collect()
        gc.freeze()
        yield


DESCRIPTION = """뉴스 WAS가 추천순 피드를 만들 때 부르는 API. WAS는 `POST /v1/recommend` 하나만 부른다.
상태 확인 API(`/healthz`, `/readyz`)는 쿠버네티스가 부르므로 이 명세에 넣지 않았다.

| 항목 | 값 |
|---|---|
| 기본 주소 | `http://10.10.0.220:8080` (GKE 내부 부하 분산기, VPC 안에서만. news-feed Cloud Run의 Direct VPC egress로 부른다) |
| 인증 | 없음(VPC 내부 전용) |
| Content-Type | `application/json`, 요청 본문 필수 |
| 응답 시간 목표 | P99 200ms (로컬 후보 200개 기준 p50 약 70ms. 클러스터는 배포 뒤 측정) |
| 상태 | 초안(합의 전). 아직 클러스터에 배포되지 않았다 |

처리 규칙
- 후보 선정, 점수 계산, 정렬, 페이지 나누기, 페이지 간 중복·누락 방지는 추천 서버가 한다. WAS는 후보를 고르지 않는다.
- 점수(`score`): 클릭 확률. 노출 자리(position)는 피처로 쓰지 않는다. position 열을 넣어 학습한 옛 모델이 올라가 있는 동안은 모든 후보가 1번 자리에 보였다고 보고 계산한다(이전과 같다). 응답의 `position`은 점수로 정렬한 뒤의 순번이다.
- 후보: 해당 분류에서 최근 7일 안에 발행된 최신 기사 200개. 후보 목록은 매시 갱신되고 추천 서버는 5분마다 다시 읽는다.
- 첫 조회 때 정렬한 목록을 30분 보관한다. 다음 페이지는 그 목록에서 이어서 꺼내므로 새 기사가 들어와도 중복·누락이 없다.
- 최신순·조회수순·좋아요순은 WAS가 DB에서 직접 조회한다. 이 API는 추천순에만 쓴다.

연결 메모
1. 첫 조회: 프런트 → WAS(추천순·분류 조건) → WAS가 `reader_id`·`category`·`subcategory`·`size`(20)로 호출
2. 받은 `items` 순서대로 기사 정보를 DB에서 가져와 응답을 만들고, 반환 기록에 `score`·`model_version`·`position`을 저장한 뒤 `next_cursor`와 함께 프런트에 응답
3. 다음 조회: 프런트가 받은 `next_cursor`를 보내면 WAS가 같은 `reader_id`·`category`·`subcategory`와 `cursor`로 호출
4. `next_cursor`가 null이면 더 줄 기사가 없다.
5. 분류 조건을 바꾸거나 새로고침하면 `cursor` 없이 첫 조회부터 부른다.

오류 처리
| HTTP 상태 | 뜻 | WAS 처리 |
|---|---|---|
| 400, `field`가 `body.cursor` | 커서가 30분 지났거나, 첫 조회와 다른 reader_id·분류로 보냈거나, 값이 깨짐 | `cursor` 없이 첫 조회부터 다시 부른다 |
| 400, 그 밖의 `field` | 필드가 없거나 범위 밖(코드 버그) | 오류 로그를 남긴다 |
| 503 `not ready` | 모델을 아직 못 읽음 | 추천 결과 없이 처리(WAS가 정함) |
| 503 `inference failed` | 피처 조회·점수 계산 실패 | 추천 결과 없이 처리(WAS가 정함) |
| 시간 초과·연결 실패 | | 503과 같이 처리 |
"""
app = FastAPI(title="뉴스 추천 API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan,
              servers=[{"url": "http://10.10.0.220:8080", "description": "GKE 내부(VPC 안에서만)"}])


def documented(model, description: str, values: dict) -> dict:
    return {"model": model, "description": description, "content": {"application/json": {"examples": values}}}


UNAVAILABLE = {503: documented(Unavailable, "모델·피처 저장소를 쓸 수 없음", examples.UNAVAILABLE)}


def openapi() -> dict:
    """검증 오류를 400으로 돌려주므로 FastAPI가 자동으로 넣는 422를 명세에서 뺀다."""
    if not app.openapi_schema:
        schema = get_openapi(title=app.title, version=app.version, description=app.description, routes=app.routes,
                             servers=app.servers)
        for path in schema["paths"].values():
            for operation in path.values():
                operation["responses"].pop("422", None)
        for name in ("HTTPValidationError", "ValidationError"):
            schema["components"]["schemas"].pop(name, None)
        app.openapi_schema = schema
    return app.openapi_schema


app.openapi = openapi


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    field = ".".join(str(part) for part in first.get("loc", []))
    return JSONResponse(status_code=400, content={"error": first.get("msg", "invalid"), "field": field})


@app.get("/healthz", include_in_schema=False, summary="프로세스 생존 확인(쿠버네티스용)")
def healthz() -> dict:
    """프로세스가 살아 있으면 200. 모델·Valkey 상태는 보지 않는다. 쿠버네티스 liveness가 부르고 WAS는 부르지 않는다."""
    return {"status": "ok"}


@app.get("/readyz", include_in_schema=False, responses=UNAVAILABLE, summary="요청을 받을 준비 확인(쿠버네티스용)")
def readyz() -> dict:
    """모델·Feast 정의·후보 목록을 다 읽었으면 200, 하나라도 읽기 전이면 503. 쿠버네티스 readiness가 부르고 WAS는 부르지 않는다.

    모델·Feast 정의 읽기에 실패하면 프로세스가 끝나고 쿠버네티스가 다시 띄운다.
    후보 목록은 첫 읽기에 실패해도 프로세스는 살아 있고 serving/refresh.py가 REFRESH_RETRY_S초마다 다시 읽는다.
    처음 읽을 때까지 503이라 롤링 배포 중에는 이전 Pod가 계속 트래픽을 받는다.
    한 번 읽은 뒤 다시 읽기가 실패하면 이전 목록을 쓰므로 200을 유지한다(모든 Pod가 같이 빠지지 않게).

    Valkey 접속은 확인하지 않는다. Valkey 장애는 /v1/recommend의 503으로 드러난다.
    """
    if not app.state.ready or app.state.pool.loaded_at is None:
        raise HTTPException(503, detail="not ready")
    return {"status": "ready", "model_versions": app.state.router.versions()}


@app.get("/v1/model", include_in_schema=False, responses=UNAVAILABLE, summary="올라간 모델 버전(운영 확인용)")
def model_version() -> dict:
    """A/B arm별로 올라간 모델 버전과 후보 목록·Feast registry를 마지막으로 다시 읽은 시각. 사람이 확인할 때 쓰고 WAS는 부르지 않는다(/v1/recommend 응답에 들어 있다).

    ab_enabled가 false면 실험을 끈 상태이고 이때 응답 ab_arm은 모두 null이다. 이유는 disabled_reason에 있다
    (MODEL_URI 버전 고정 롤백이면 pinned_model_uri, treatment 모델을 못 읽었거나 control과 같은 버전이라 대체했으면 fallback_arms).
    arm_models는 ab.yaml이 arm마다 정한 MLflow 모델(models:/pctr@champion 등), model_versions는 실제로 읽은 버전이다.
    legacy_position_arms는 position 열을 넣어 학습한 옛 모델을 쓰는 arm이다(serving/matrix.py LEGACY_FILL). 비어 있으면 모든 arm이 지금 열 모델이다.
    refresh의 age_s가 interval_s보다 훨씬 크거나 consecutive_failures가 쌓이면 오래된 후보 목록·registry를 쓰고 있다.
    """
    if not app.state.ready:
        raise HTTPException(503, detail="not ready")
    router = app.state.router
    refresh = getattr(app.state, "refresh", {})
    return {"experiment": router.config.experiment, "ab_enabled": router.disabled_reason is None,
            "disabled_reason": router.disabled_reason, "pinned_model_uri": router.pinned,
            "fallback_arms": list(router.fallback_arms), "model_versions": router.versions(),
            "legacy_position_arms": [arm.name for arm in router.config.arms if router.models[arm.name].legacy],
            "arm_models": {arm.name: arm.uri for arm in router.config.arms},
            "percents": {arm.name: arm.percent for arm in router.config.arms},
            "candidates_generated_at": app.state.pool.generated_at,
            "refresh": {name: status.snapshot() for name, status in refresh.items()}}


def recommend_matrix(store, articles: ArticleCache | None, reader_id: str, candidates: list[str], request_time,
                     names: list[str] | None = None):
    """/v1/recommend의 모델 입력 행렬. 기사 피처 캐시가 있으면 쓰고, 없으면 Feast로 모두 읽는다. 두 경로의 값은 같다.

    names는 이 arm 모델의 feature 이름이다(serving/matrix.py check_names). 옛 열 모델은 position=1을 받는다.
    """
    if articles is not None:
        return cached_matrix(store, articles, reader_id, candidates, request_time, SCORE_POSITION, names)
    return to_matrix(fetch_online(store, reader_id, candidates, request_time,
                                  positions=[SCORE_POSITION] * len(candidates)), names)


@app.post("/v1/recommend", response_model=RecommendResponse, summary="추천 피드 한 페이지", responses={
    200: documented(RecommendResponse, "추천 순서의 기사 ID·점수. 신규 독자도 200이다.", examples.RECOMMEND_RESPONSES),
    400: documented(BadRequest, "필드가 틀렸거나 cursor가 만료·불일치", examples.RECOMMEND_BAD_REQUESTS),
    **UNAVAILABLE,
})
def recommend(request: RecommendRequest = Body(openapi_examples=examples.RECOMMEND_REQUESTS)) -> RecommendResponse:
    """독자 1명의 추천 피드를 size개씩 돌려준다. 자세한 흐름은 맨 위 설명을 본다."""
    if not app.state.ready:
        raise HTTPException(503, detail="not ready")
    filters = (request.reader_id, request.category, request.subcategory)
    lists = app.state.lists

    if request.cursor is not None:
        try:
            list_id, offset = decode_cursor(request.cursor)
            saved = load_ranking(lists, list_id, *filters)
            items, next_cursor = page(saved, list_id, offset, request.size)
        except CursorError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc), "field": "body.cursor"})
        except Exception as exc:
            logger.exception("추천 목록 읽기 실패 request_id=%s", request.request_id)
            raise HTTPException(503, detail="inference failed") from exc
        # 다음 페이지는 첫 조회 때의 모델·arm을 그대로 쓴다(그사이 재배포로 비율이 바뀌어도 한 목록은 한 모델).
        # A/B 배포 전에 저장한 목록에는 ab_arm이 없다. 그 목록은 지금 arm으로 고른 모델이 아니므로 null(실험 미참여)이다.
        return RecommendResponse(model_version=saved["model_version"], ab_arm=saved.get("ab_arm"),
                                 next_cursor=next_cursor, items=[
            RecommendItem(article_id=a, score=s, position=p) for p, a, s in items])

    arm, model = app.state.router.pick(request.reader_id)
    try:
        candidates = app.state.pool.pick(request.category, request.subcategory)
        ranked: list[tuple[str, float]] = []
        if candidates:
            # 후보 순서(최신순)가 점수에 들어가지 않게 모두 같은 위치(SCORE_POSITION)에 보였다고 보고 점수를 낸다.
            # 행렬은 이 arm 모델의 열로 만든다. 옛 모델(position 열)은 position=1(LEGACY_FILL)을 받는다.
            matrix = recommend_matrix(app.state.store, app.state.articles, request.reader_id, candidates,
                                      datetime.now(timezone.utc), model.feature_names())
            scores = check_scores(model.predict(matrix), len(candidates))
            # 점수가 같으면 후보 순서(최신순)를 지킨다
            order = sorted(range(len(candidates)), key=lambda i: -scores[i])
            ranked = [(candidates[i], float(scores[i])) for i in order]
        version = model.version
        list_id = save_ranking(lists, *filters, version, ranked, ab_arm=arm)
        items, next_cursor = page({"items": ranked}, list_id, 0, request.size)
    except Exception as exc:
        logger.exception("추천 실패 request_id=%s", request.request_id)
        raise HTTPException(503, detail="inference failed") from exc
    return RecommendResponse(model_version=version, ab_arm=arm, next_cursor=next_cursor, items=[
        RecommendItem(article_id=a, score=s, position=p) for p, a, s in items])


@app.post("/v1/rank", include_in_schema=False, response_model=RankResponse, summary="후보 기사 순위 매기기", responses={
    200: documented(RankResponse, "추천 순서. 신규 독자도 200이다.", examples.RESPONSES),
    400: documented(BadRequest, "필드가 없거나 형식이 틀림", examples.BAD_REQUESTS),
    **UNAVAILABLE,
})
def rank(request: RankRequest = Body(openapi_examples=examples.REQUESTS)) -> RankResponse:
    """독자 1명과 후보 기사를 받아 기사를 열 확률(pctr)이 높은 순서로 돌려준다.

    - 누가·언제: 뉴스 WAS가 피드 요청마다 후보를 조회한 뒤 한 번 부른다. 기사마다 따로 부르지 않는다.
    - 200: ranked 순서대로 보여 주고 unscored를 뒤에 붙인다. 신규 독자도 200이다.
    - 400: 요청이 틀렸다(코드 버그). 추천 없이 응답하고 오류 로그를 남긴다.
    - 503·시간 초과·연결 실패: 추천 없이 응답한다. 반환 기록은 score=NULL, model_version="fallback"을 제안한다.
    """
    if not app.state.ready:
        raise HTTPException(503, detail="not ready")

    arm, model = app.state.router.pick(request.reader_id)
    top_k = len(request.candidates) if request.top_k is None else request.top_k
    if top_k > len(request.candidates):
        return JSONResponse(status_code=400, content={
            "error": "top_k는 1 이상, candidates 개수 이하여야 한다", "field": "body.top_k"})

    known = [(article_id, position)
             for position, article_id in enumerate(request.candidates, start=1)
             if ARTICLE_ID.match(article_id)]
    unscored = [
        ReasonItem(article_id=article_id, reason="UNKNOWN_ARTICLE")
        for article_id in request.candidates if article_id not in {item[0] for item in known}
    ]
    if not known:
        return RankResponse(
            request_id=request.request_id, model_version=model.version, ab_arm=arm,
            features_as_of=request.context.request_time.isoformat(),
            ranked=[], defaulted=[], unscored=unscored,
        )

    try:
        online = fetch_online(
            app.state.store, request.reader_id,
            [article_id for article_id, _ in known], request.context.request_time,
            [position for _, position in known],
        )
        # 옛 모델(position 열)은 이 PR 전처럼 요청 순번을 position으로 받는다(request_position=True).
        # 같은 모델·같은 요청이면 추론 서버 이미지만 바꿔도 pctr·순위가 같다. 지금 열 모델은 순번을 쓰지 않는다.
        matrix = to_matrix(online, model.feature_names(), request_position=True)
        pctrs = check_scores(model.predict(matrix), len(known))
    except Exception as exc:
        logger.exception("추론 실패 request_id=%s", request.request_id)
        raise HTTPException(503, detail="inference failed") from exc

    reader_missing, article_missing = missing_flags(online)
    scored = sorted(
        [(article_id, float(pctr), missing)
         for (article_id, _), pctr, missing in zip(known, pctrs, article_missing)],
        key=lambda row: row[1], reverse=True,
    )[:top_k]
    ranked = [
        RankedItem(article_id=article_id, pctr=pctr, rank=index)
        for index, (article_id, pctr, _) in enumerate(scored, start=1)
    ]
    defaulted = []
    for article_id, _, article_is_missing in scored:
        if article_is_missing:
            defaulted.append(ReasonItem(article_id=article_id, reason="ARTICLE_FEATURES_NOT_FOUND"))
        elif reader_missing:
            defaulted.append(ReasonItem(article_id=article_id, reason="READER_FEATURES_NOT_FOUND"))

    return RankResponse(
        request_id=request.request_id,
        model_version=model.version,
        ab_arm=arm,
        # TODO: 온라인 store의 피처 기준 시각을 읽을 수 있게 되면 바꾼다.
        features_as_of=request.context.request_time.isoformat(),
        ranked=ranked,
        defaulted=defaulted,
        unscored=unscored,
    )
