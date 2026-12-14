# 추천 서버 `/v1/recommend`

뉴스 WAS가 독자·분류 조건을 보내면 후보(최신 기사)를 골라 Feast online store 피처로 PCTR을 계산하고, 추천 순서대로 20개씩 커서와 함께 돌려준다. 요청·응답은 `serving/openapi.json`에 적는다. 설계 배경은 [청사진](https://asac-news-rec.github.io/blueprint/overview.html#c2)에 있다.

## 실행

로컬(SQLite online store + 로컬 모델):

```bash
uv sync --frozen --extra serving
FEAST_FS_YAML=feature_store.yaml \
MODEL_PATH=models/lgbm.txt \
uv run --frozen --extra serving uvicorn serving.app:app --host 0.0.0.0 --port 8080
```

로컬에서도 `CANDIDATES_PATH`로 후보 목록 파일을 주지 않으면 `/readyz`가 503이다(후보 목록을 처음 읽을 때까지 준비 전).

GCP(Valkey online store + MLflow 모델, arm마다 `serving/ab.yaml`의 모델):

```bash
FEAST_FS_YAML=feature_store.gcp.yaml \
GCP_PROJECT_ID=final-project-513508 \
FEAST_BQ_TEMP_DATASET=dev_yoonmo \
FEAST_REGISTRY_PATH=gs://final-project-513508-model-artifacts/feast/registry.pb \
VALKEY_HOST=valkey.valkey.svc.cluster.local \
MLFLOW_TRACKING_URI=http://mlflow.mlflow.svc.cluster.local:5000 \
MODEL_URI=models:/pctr@champion \
uv run --frozen --extra serving uvicorn serving.app:app --host 0.0.0.0 --port 8080
```

`GCP_PROJECT_ID`·`FEAST_BQ_TEMP_DATASET`은 `feature_store.gcp.yaml`의 offline store 설정이 읽는다. 서빙은 offline store를 쓰지 않지만 값이 없으면 설정을 읽지 못한다.

MLflow 서버가 아직 없으면 `MLFLOW_TRACKING_URI`·`MODEL_URI` 대신 GCS 파일을 읽는다(임시):

```bash
MODEL_PATH=gs://final-project-513508-model-artifacts/models/pctr/lgbm.txt
```

## 이미지

```bash
docker build -f serving/Dockerfile -t <registry>/inference-server:<커밋 SHA 7자리> .
```

모델은 이미지에 넣지 않는다. Python 3.12, 포트 8080, 비루트 사용자(uid 10001)로 돈다.

## 추천 후보 목록

`POST /v1/recommend`의 후보는 매시 `feast_materialize` DAG의 `export_candidates`가 쓰는 `candidates.json`이다(최근 7일 기사, 최신순).
추천 서버는 이 파일을 5분마다 요청 밖에서 다시 읽는다(아래 「GCS 읽기는 요청 밖에서」). 위치는 `CANDIDATES_PATH`로 정하고, 없으면 `FEAST_REGISTRY_PATH`와 같은 폴더의
`candidates.json`을 읽는다. 정렬한 목록은 `VALKEY_HOST`의 `rec:list:*` 키에 30분 둔다(`VALKEY_HOST`가 없으면 메모리).

| 환경변수 | 기본값 | 정하는 것 |
|---|---|---|
| `CANDIDATES_PATH` | registry 옆 `candidates.json` | 후보 목록 파일 |
| `CANDIDATE_LIMIT` | 200 | 한 번에 점수를 매길 최신 기사 수 |
| `CANDIDATES_REFRESH_S` | 300 | 후보 목록을 다시 읽는 간격(초) |
| `RANKED_LIST_TTL_S` | 1800 | 커서가 유효한 시간(초) |

## GCS 읽기는 요청 밖에서

요청은 메모리에 있는 후보 목록(`app.state.pool`)과 Feast store(`app.state.store`)만 쓰고 GCS를 부르지 않는다.
GCS에서 다시 읽는 일은 `serving/refresh.py`의 백그라운드 작업 2개가 `asyncio.to_thread`로 이벤트 루프 밖 스레드에서 한다. 같은 파일의 세 번째 작업은 기사 피처 캐시를 채운다(아래 「기사 피처 캐시」).

| 읽는 것 | 시작할 때 | 다시 읽기 | 반영까지 최대 | 실패하면 |
|---|---|---|---|---|
| 후보 목록 `candidates.json` | `lifespan`에서 한 번 | `CANDIDATES_REFRESH_S`(300)초마다 `CandidatePool.load()` | 300초 | 이전 목록을 쓰고 `REFRESH_RETRY_S`(30)초 뒤 다시 읽는다 |
| Feast registry `registry.pb` | `lifespan`에서 한 번 | `FEAST_REGISTRY_REFRESH_S`(600)초마다 새 `FeatureStore`를 만들어 registry를 읽은 뒤 `app.state.store`를 바꿔 끼운다 | 600초 | 쓰던 store를 그대로 두고 `REFRESH_RETRY_S`초 뒤 다시 읽는다 |

- 후보 목록을 시작할 때 못 읽어도 서버는 뜬다. 처음 읽을 때까지 `/readyz`가 503이라 쿠버네티스가 이 Pod로 트래픽을 보내지 않는다. `REFRESH_RETRY_S`초마다 다시 읽고, 읽으면 `/readyz`가 200이 된다. 롤링 배포(`replicas: 1`, `maxSurge`·`maxUnavailable` 25%라 Pod 수로는 1·0)에서는 그동안 이전 Pod가 계속 받는다.
- 배포가 아닌 재시작(OOM, 노드 교체)이면 이전 Pod가 없다. 후보 목록을 읽을 때까지 Service에 ready 엔드포인트가 없어 WAS는 503 대신 연결 실패를 받는다. WAS는 둘을 같은 fallback으로 처리한다(`/v1/recommend` 설명의 오류 표).
- 한 번 읽은 뒤의 다시 읽기 실패는 `/readyz`를 바꾸지 않는다. 이전 목록으로 계속 추천한다.
- registry를 시작할 때 못 읽으면 프로세스가 끝나고 쿠버네티스가 다시 띄운다.
- `serving/app.py` `load_store()`는 서빙 store만 registry `cache_ttl_seconds`를 0(만료 없음)으로 바꾼다. Feast 0.68 기본값 600초면 만료된 뒤 첫 요청이 그 안에서 registry를 다시 받는다. `feature_store.gcp.yaml`은 Airflow materialize·학습도 쓰므로 고치지 않는다.
- `load_store()`는 서빙 store만 registry `serve_features_while_materializing`을 true로 바꾼다(#106). Airflow `feast_materialize`는 도는 동안 registry의 feature view 상태를 `MATERIALIZING`으로 적어 둔다. 그 registry를 읽은 서버는 기본값(false)이면 `get_online_features`가 `ValueError`를 내고 `/v1/recommend`가 503이 된다. registry를 600초마다 다시 읽으므로, materialize 중에 읽으면 다음 읽기까지 최대 10분 동안 503이 이어질 수 있다. true면 Valkey에 마지막으로 적재된 값을 돌려준다. 시작 로그의 Feast 경고("registry_type is 'file' … typically has no effect")와 달리 상태 검사(`feast.utils._get_feature_views_to_use`)는 file registry에서도 이 값을 본다(`tests/test_serving_refresh.py`).
- Feast 0.68 파일 registry(`feast.infra.registry.registry.Registry`)는 `cache_mode: thread`를 줘도 백그라운드 갱신을 하지 않는다. 쓰던 store의 `refresh_registry()`는 registry 잠금을 잡은 채 GCS를 읽어 그동안 요청이 기다린다. 그래서 새 store로 바꿔 끼운다.
- `serving/features.py` `fetch_online()`은 `get_feature_service(SERVICE, allow_cache=True)`로 부른다. Feast 기본값 `allow_cache=False`는 부를 때마다 registry를 GCS에서 새로 받는다(bucket 조회·존재 확인·다운로드 3번).
- 시작할 때도 registry를 읽은 뒤 요청을 받기 전에(`lifespan`의 `yield` 전) 같은 방법으로 Valkey 연결을 미리 연다. 실패하거나 `VALKEY_WARMUP_TIMEOUT_S`(5)초 안에 안 끝나도 서버는 뜬다(WARNING 로그). `feature_store.gcp.yaml`의 `connection_string`에 `socket_connect_timeout`이 없어, 패킷이 응답 없이 버려지면 OS TCP 연결 시간 초과(Linux 약 2분)까지 기다리기 때문이다. 그동안 `/healthz`도 응답하지 않아 liveness가 Pod를 다시 띄울 수 있다.
- registry를 다시 읽은 새 store는 바꿔 끼우기 전에 `fetch_online`을 없는 독자·기사 1건으로 불러 Valkey 연결을 미리 연다(`warm_online`). Feast 0.68 `RedisOnlineStore`는 클라이언트를 처음 읽을 때 만들기 때문에, 안 하면 바꿔 끼운 뒤 첫 요청이 연결을 연다. 미리 열기에 실패해도 바꿔 끼운다(WARNING 로그).
- 쓰던 store의 Valkey 연결은 닫지 않는다. 바꿔 끼우는 순간 쓰던 store로 처리 중인 요청이 있을 수 있고, Feast 0.68에는 동기 Redis 클라이언트를 닫는 API가 없다(`FeatureStore.close()` → `OnlineStore.close()`는 아무것도 하지 않는다). 쓰던 store가 수거되면 redis-py `Connection.__del__`이 닫는다.
- 서버가 끝나면 작업을 모두 취소한다.

### 다시 읽기가 오래 실패할 때 알아채기

- 실패할 때마다 ERROR 로그를 남긴다. 메시지에 연속 실패 수와 마지막 성공 뒤 지난 초가 들어간다(예: `Feast registry 다시 읽기 실패(연속 120번, 마지막 성공 3600.2초 전)`). 같은 값이 `extra`의 `refresh_job`·`consecutive_failures`·`last_success_age_s`에도 있어 JSON 로그(#89)에서는 field가 된다.
- `GET /v1/model`의 `refresh`에 작업별 `last_success_at`·`age_s`·`consecutive_failures`·`interval_s`가 있다. `age_s`가 `interval_s`보다 훨씬 크면 오래된 후보 목록·registry를 쓰고 있다. `candidates_generated_at`은 DAG가 후보 목록을 만든 시각이다.

```bash
curl localhost:8080/v1/model
# {"ab_enabled": true, "model_versions": {"control": "...", "treatment": "..."}, ..., "candidates_generated_at": "...",
#  "refresh": {"candidates": {"last_success_at": "...", "age_s": 12.3, "consecutive_failures": 0, "interval_s": 300},
#              "registry": {"last_success_at": "...", "age_s": 3600.2, "consecutive_failures": 120, "interval_s": 600},
#              "article_features": {"last_success_at": "...", "age_s": 41.0, "consecutive_failures": 0, "interval_s": 60}}}
```

| 환경변수 | 기본값 | 정하는 것 |
|---|---|---|
| `FEAST_REGISTRY_REFRESH_S` | 600 | Feast registry를 다시 읽는 간격(초) |
| `REFRESH_RETRY_S` | 30 | 다시 읽기에 실패했을 때 다음 시도까지(초) |
| `VALKEY_WARMUP_TIMEOUT_S` | 5 | 시작할 때 Valkey 연결을 미리 여는 데 기다리는 상한(초) |

## 기사 피처 캐시

`/v1/recommend`는 후보 기사의 온라인 피처(`article_profile`의 `a_emb`·`category`·`published_ts`)를 요청마다 읽지 않고 메모리(`app.state.articles`, `serving/features.py` `ArticleCache`)에서 꺼낸다. 기사 피처는 독자와 상관없고 매시 `feast_materialize` DAG만 바꾸기 때문이다.

| 피처 | 요청에서 하는 일 |
|---|---|
| 기사: `a_emb`, `category`, `published_ts` | `ArticleCache.get()`으로 메모리에서 꺼낸다. 캐시에 없는 기사만 그 요청에서 Feast로 읽는다 |
| 독자: `u_emb`, `hist_clicks`, `last_click_ts`, `hist_exposures` | Feast `get_online_features` 1행 |
| 독자×기사: `already_opened`, `already_seen` | Feast `get_online_features` 후보 수만큼(정수 2개) |
| 요청 시각: `article_age_h`, `hour`, `hours_since_last_click` | registry에 등록된 on-demand view `request_context`의 함수를 그대로 부른다(`context_transform`) |
| `position` | 옛 열 모델(`position` 포함)만 `LEGACY_FILL`(1)로 채운다. 지금 열 모델은 쓰지 않는다 |

- 입력 행렬은 `serving/features.py` `cached_matrix(..., names)`가 만든다. `names`는 그 arm 모델의 feature 이름이다. 일반 열은 학습과 같은 `serving/matrix.py` `head_matrix()`를 거친다(모델의 열 순서, `FILL_ZERO` 결측 0, 옛 열이면 `position`=1).
- **학습–서빙 일관성**: `cached_matrix()`의 행렬은 Feast로 모두 읽는 경로 `to_matrix(fetch_online(...))`와 dtype·shape·값(NaN 위치 포함)이 같다. `tests/test_serving_feature_cache.py`가 실제 `definitions.py`를 등록한 store로 두 경로를 비교한다(독자 피처 있음·클릭 없음·프로필 없음·신규, 피처 없는 기사, 캐시에 없는 기사, 요청 시각·position). feature service `ctr_lgbm_v1`의 피처가 바뀌면 같은 테스트의 `test_cache_features_cover_the_feature_service`가 실패한다.
- `/v1/rank`(내부 확인용)는 그대로 `fetch_online`으로 모두 읽는다. 배포 뒤 같은 독자·후보로 두 API의 점수를 비교할 수 있다.
- 채우기: 시작할 때(`lifespan`의 `yield` 전) 후보 목록 전체를 한 번 읽고, 그 뒤 `ARTICLE_FEATURES_REFRESH_S`(60)초마다 백그라운드 작업이 채운다. 평소에는 캐시에 없는 기사와 임베딩이 없던 기사만 읽고, `ARTICLE_FEATURES_FULL_REFRESH_S`(300)초마다 전부 다시 읽는다. 후보 목록에서 빠진 기사는 버린다. `ARTICLE_FEATURES_CHUNK`(200)건씩 읽고 묶음 사이에 `ARTICLE_FEATURES_PAUSE_S`(0.02)초 쉰다.
- 캐시와 Valkey가 다를 수 있는 시간
  - 후보 목록에 새로 들어온 기사: 없다. 캐시에 없으면 그 요청에서 Feast로 읽는다.
  - 임베딩이 없던 기사가 materialize로 생긴 경우: 최대 `ARTICLE_FEATURES_REFRESH_S`(60)초. 그동안은 이전처럼 `a_emb` NaN으로 점수를 낸다.
  - 이미 있는 기사 피처 값이 바뀐 경우: 최대 `ARTICLE_FEATURES_FULL_REFRESH_S`(300)초, 곧 5분. `transform/sql/build_feast_sources.sql`의 `article_profile`은 기사별 발행 시각·카테고리·임베딩이라 평소에는 바뀌지 않는다.
- 시작할 때 캐시를 못 채우거나(`ARTICLE_FEATURES_WARMUP_TIMEOUT_S`(15)초 초과 포함) 채우기가 실패해도 서버는 뜨고 응답 값은 같다. 캐시에 없는 기사를 요청이 Feast로 읽어 느릴 뿐이다. 실패는 `/v1/model`의 `refresh.article_features`와 ERROR 로그로 보인다.
- `FEATURE_CACHE=0`이면 캐시를 만들지 않고 이전처럼 요청마다 Feast로 모두 읽는다(문제가 생겼을 때 되돌리는 용도).
- 메모리: 후보 5,000건(`CANDIDATE_MAX`) × 768 × 4바이트 ≈ 15MB. 바꿔 끼우는 동안 잠깐 2배다.

| 환경변수 | 기본값 | 정하는 것 |
|---|---|---|
| `FEATURE_CACHE` | 1 | 0이면 기사 피처 캐시를 끈다 |
| `ARTICLE_FEATURES_REFRESH_S` | 60 | 새 후보 기사·임베딩 없던 기사를 캐시에 채우는 간격(초) |
| `ARTICLE_FEATURES_FULL_REFRESH_S` | 300 | 캐시의 모든 기사를 다시 읽는 간격(초) |
| `ARTICLE_FEATURES_CHUNK` | 200 | Feast에서 한 번에 읽는 기사 수 |
| `ARTICLE_FEATURES_PAUSE_S` | 0.02 | 묶음 사이에 쉬는 시간(초) |
| `ARTICLE_FEATURES_WARMUP_TIMEOUT_S` | 15 | 시작할 때 캐시 채우기를 기다리는 상한(초) |

### 전체 GC 멈춤

`lifespan`이 `yield` 직전에 `gc.collect()` 뒤 `gc.freeze()`를 부른다. 시작하며 만든 객체(라이브러리·registry·후보 목록·기사 피처 캐시)를 GC 검사 대상에서 뺀다. 안 빼면 2세대 GC가 돌 때마다 이 객체를 모두 훑어 그 요청이 멈춘다(로컬 측정: 126요청마다 한 번, 120~240ms). 시작할 때 있던 객체 중 나중에 순환 참조로만 남는 것(예: 처음 만든 `FeatureStore`)은 수거되지 않는다. `gc.freeze()`는 부른 시점에 살아 있는 객체만 옮긴다. 그래서 시작 뒤 `reload_store()`(600초마다)가 만드는 새 `FeatureStore`·registry와 `ArticleCache.refresh()`가 만드는 새 기사 피처는 다시 GC 검사 대상이 되고, 2세대 GC가 훑는 양은 서버가 도는 동안 그만큼 다시 늘어난다. 아래 측정의 갱신 경우(1초마다 전부 다시 읽기, 2초마다 store 바꿔 끼우기)가 이 상태를 포함한 값이다.

### 로컬 측정

로컬 Valkey 9 컨테이너에 `definitions.py`의 정의로 가짜 피처를 넣었다(기사 5,000건 중 3%는 피처 없음, 독자 50명 + 신규 독자 10명, 독자×기사 15,000행). `TestClient`로 `lifespan`을 띄우고 CPU 1개에 묶어(`taskset`, 운영 limit `cpu: 1`) `/v1/recommend`(후보 200건, `size` 20)를 순차로 불렀다. 모델은 1,545열로 학습한 LightGBM 100그루다.

| 코드 | 횟수 | P50 | P95 | P99 | max |
|---|---|---|---|---|---|
| 이전(#99, `b298a8f`) | 200 | 80.1ms | 95.5ms | 178.0ms | 190.0ms |
| `FEATURE_CACHE=0`(`gc.freeze`만) | 200 | 79.6ms | 93.5ms | 102.9ms | 105.1ms |
| 기사 피처 캐시 + `gc.freeze` | 200 | 22.5ms | 28.2ms | 32.8ms | 35.5ms |
| 이전(#99, `b298a8f`) | 1,000 | 94.6ms | 136.5ms | 212.2ms | 378.1ms |
| `FEATURE_CACHE=0`(`gc.freeze`만) | 1,000 | 77.9ms | 92.3ms | 101.1ms | 151.5ms |
| 기사 피처 캐시 + `gc.freeze` | 1,000 | 17.2ms | 20.6ms | 23.4ms | 31.3ms |
| 캐시 + 1초마다 5,000건 전부 다시 읽기(`ARTICLE_FEATURES_REFRESH_S=1`, `ARTICLE_FEATURES_FULL_REFRESH_S=0`) | 1,000 | 21.9ms | 47.6ms | 54.0ms | 66.2ms |
| 캐시 + 2초마다 registry store 바꿔 끼우기(`FEAST_REGISTRY_REFRESH_S=2`) | 2,000 | 18.0ms | 21.6ms | 31.1ms | 43.7ms |

- 세 코드의 응답(독자 60명의 상위 20건 기사 ID·점수)은 서로 같았다.
- 운영 Pod는 로컬보다 느리다. 12/10 운영 측정에서 후보가 1건에서 200건으로 늘 때 156ms가 더 들었고, 같은 운영 데이터를 로컬에서 돌리면 64ms였다(약 2.4배). 운영 값은 배포 뒤 bastion 순차 200회로 다시 잰다.

## API 명세

`serving/openapi.json`(OpenAPI 3.1)이 명세다. 서버를 띄우면 `/docs`(화면)와 `/openapi.json`에서도 본다. 코드를 바꾸면 다시 만든다.

```bash
uv run --frozen --extra serving python -c "import json; from serving.app import app; print(json.dumps(app.openapi(), ensure_ascii=False, indent=2))" > serving/openapi.json
```

## A/B 테스트

`serving/ab.yaml`이 arm(이름, MLflow 등록 모델, alias, 비율)을 정한다. 지금은 `control`(`pctr@champion`, LightGBM) 50 / `treatment`(`pctr_xgb@champion`, XGBoost) 50이다. 실험 이름은 `pctr-ab-002`다.

- 12/8 멘토링: 같은 LightGBM의 학습 날짜만 다른 champion·challenger(`pctr-ab-001`)는 A/B로 보기 어렵다. 그래서 같은 training set·피처로 학습한 다른 모델(XGBoost)과 비교한다. 매일 재학습·champion 교체는 모델마다 그대로 한다(`training/README.md`).
- 독자는 `sha256(salt:reader_id) % 100` 버킷으로 arm에 고정된다. 같은 독자는 서버가 여러 대여도, 재시작해도 같은 arm이다.
- arm 모델은 `models:/{model}@{alias}`로 읽는다(`models:/pctr@champion`, `models:/pctr_xgb@champion`). `serving/model.py`가 MLmodel의 flavor(lightgbm·xgboost)를 보고 읽는다. 두 모델 모두 `predict`가 보정된 확률을 낸다.
- 첫 arm URI는 Deployment env `MODEL_URI`(`models:/pctr@champion`)와 같아야 한다. 다르면 롤백으로 본다(아래).
- 첫 arm(control) 모델을 못 읽으면 서버는 뜨지 않는다. MLflow 장애도 시작을 멈춘다(쿠버네티스가 다시 띄운다).
- 다른 arm은 등록 모델·alias가 MLflow에 없거나, 다시 띄워도 못 읽는 모델(피처 열이 지금 열도 옛 열(`position`)도 아님, 이미지에 xgboost가 없음, xgboost가 모델 파일을 못 읽음)이면 첫 arm 모델로 점수를 내고 **실험 전체를 끈다**(경고 로그). 첫 배포처럼 `pctr_xgb@champion`이 아직 없을 때가 이 경우다. treatment 모델 하나 때문에 추론 서버가 뜨지 못하는 일은 없다.
- 이 상태는 `train_pctr`가 감지하지 않는다. `restart_inference_server`는 MLflow 버전과 Deployment annotation만 비교하므로, 버전이 같으면 실험이 꺼져 있어도 재시작하지 않는다(재시작해도 같은 모델을 다시 못 읽는다). `/v1/model`의 `ab_enabled`·`fallback_arms`와 시작 경고 로그로 본다.
- 다른 URI의 arm이 같은 버전을 읽으면(예: 같은 등록 모델의 두 alias를 arm별로 조회하는 사이에 `train_lgbm`이 alias를 옮김) 두 arm 점수가 같으므로 실험 전체를 끈다(`fallback_arms`, 경고 로그). 지금 설정(`pctr`·`pctr_xgb`)은 등록 모델이 달라 `model_version`이 겹치지 않는다.
- 실험을 끈 동안 응답 `ab_arm`과 저장 목록의 arm은 모두 null이다. 두 arm이 같은 모델이라 arm별 집계에 넣으면 차이가 희석되기 때문이다. 대체한 arm만 null로 두면 남은 arm과 비교할 대상이 없어서 전체를 끈다.
- 상태는 `/v1/model`의 `ab_enabled`, `disabled_reason`, `fallback_arms`, `arm_models`(arm별 설정 URI), `model_versions`(실제로 읽은 버전)로 본다. `pctr_xgb@champion`이 생기면 `train_pctr`가 추론 서버를 재시작하고, 재시작 뒤 실험이 켜진다.
- 응답 `ab_arm`은 독자의 arm, `model_version`은 실제로 점수를 낸 모델이다(`pctr@8`, `pctr_xgb@1`). 모델별 CTR은 반환 기록의 `model_version`으로 집계한다.
- 다음 페이지(`cursor`)는 첫 조회 때의 arm·모델을 그대로 쓴다. A/B 배포 전에 저장한 목록(30분 보관)의 다음 페이지는 `ab_arm`이 null(실험 미참여)이다. arm별 집계에서 null은 뺀다.
- 비율을 환경 변수로 두지 않는다. 부하 시험이든 운영이든 같은 비율로 나뉘게 하려는 것이다(12/5 멘토링). 비율을 바꾸면 이미지를 다시 배포한다.
- `salt`를 바꾸면 독자가 다시 섞인다. 새 실험을 시작할 때만 `experiment`와 같이 바꾼다. arm의 모델을 바꾸면 새 실험이다.
- `MODEL_URI` 없이 GCS·로컬 파일 모델로 띄우면 모든 arm이 그 모델 하나를 쓴다(GCS·로컬 파일은 LightGBM만 읽는다).
- arm의 `model`·`alias`를 바꾸면 `dags/train_pctr.py`의 `SERVING_ARMS`도 같이 바꾼다. `train_pctr`는 두 arm 모델 중 하나라도 champion이 바뀌면 추론 서버를 재시작한다.

### 롤백

- 특정 버전으로 되돌리기: Deployment env를 `MODEL_URI=models:/pctr/5`(버전 고정)로 바꾼다. Pod template이 바뀌므로 쿠버네티스가 롤링 재시작한다.
- `MODEL_URI`가 `models:/pctr@champion`(첫 arm alias)이 아니면 서버는 그 모델 하나로 점수를 내고 실험을 끈다(시작 때 경고 로그).
- 실험을 끈 동안 응답 `ab_arm`과 저장 목록의 arm은 모두 null(실험 미참여)이다. 그래서 롤백 구간 노출은 arm별 집계에서 빠진다.
- 확인: `/v1/model`이 `"ab_enabled": false`, `"pinned_model_uri": "models:/pctr/5"`를 돌려준다. 반환 기록에는 그 구간의 `model_version`이 `models:/pctr/5`로 남는다(`ab_arm`을 저장하면 null).
- 롤백 중에도 `train_pctr`는 alias가 바뀌면 추론 서버를 재시작한다. env는 바꾸지 않으므로 서버는 계속 고정 버전을 읽는다.
- 롤백 해제: 사람이 Deployment env를 `MODEL_URI=models:/pctr@champion`으로 되돌린다(DAG는 env를 바꾸지 않는다). env가 바뀌면 쿠버네티스가 롤링 재시작한다. 그 전에 MLflow에서 `pctr@champion`·`pctr_xgb@champion`이 내보낼 버전을 가리키는지 확인한다.
- 해제 확인: `/v1/model`이 `"ab_enabled": true`이고 arm별 `model_versions`가 두 champion 버전인지 본다.
- XGBoost arm만 문제면 MLflow에서 `pctr_xgb`의 `champion` alias를 이전 버전으로 옮긴다(또는 지운다. 지우면 실험이 꺼지고 모두 LightGBM으로 점수를 낸다. 다음 학습이 새 모델을 다시 champion으로 올릴 수 있으니 오래 끌 때는 `MODEL_URI` 고정을 쓴다). 다음 `train_pctr` 실행이 재시작한다.
- 모델만 바꾸고 A/B는 유지하려면 env 대신 MLflow에서 그 등록 모델의 `champion` alias를 그 버전으로 옮긴다. 다음 `train_pctr` 실행이 재시작한다(바로 내보내려면 `kubectl rollout restart`).

### 배포(롤링 재시작) 중 실험

롤링 재시작 동안에는 옛 Pod와 새 Pod가 같이 응답한다(`replicas: 1`이어도 기본 `maxSurge`로 새 Pod가 먼저 뜬다). 독자의 arm은 해시라 바뀌지 않지만, 옛 Pod와 새 Pod는 같은 arm에 다른 모델 버전을 쓸 수 있다.

- 매일 `train_pctr` 재시작(자동): 실험을 끄지 않는다. 반환 기록은 행마다 `(ab_arm, model_version)`이 남으므로, arm별 집계는 두 값으로 묶고 그 arm이 그날 쓰는 버전이 아닌 행을 뺀다. 섞이는 구간은 `restart_inference_server` 시작부터 `rollout_done`까지다.
- 사람이 이미지나 env를 바꿔 배포할 때 실험을 잠시 끄는 절차:
  1. `/v1/model`에서 지금 control arm 버전(N)을 확인한다.
  2. 새 이미지와 함께 Deployment env를 `MODEL_URI=models:/pctr/N`(버전 고정)으로 바꿔 배포한다. 새 Pod는 실험을 끄고(`ab_arm` null) 옛 Pod는 끝날 때까지 기존 arm·버전으로 응답한다. 그래서 한 arm에 두 버전이 섞이지 않는다.
  3. 롤아웃이 끝나면 `/v1/model`이 `"ab_enabled": false`인지 본다.
  4. 새 이미지가 정상이면 env를 `MODEL_URI=models:/pctr@champion`으로 되돌린다. 이때 옛 Pod는 null이고 새 Pod는 같은 alias 해석으로 arm을 나누므로, 역시 한 arm에 두 버전이 섞이지 않는다. 롤아웃 도중에 alias가 옮겨지면 이 보장이 깨지므로 `train_pctr` 실행 시간을 피해서 한다.
  5. `/v1/model`이 `"ab_enabled": true`이고 arm별 `model_versions`가 champion·challenger 버전인지 본다.
- Deployment env는 infra 레포가 관리하므로 2·4번은 infra 담당과 같이 한다.

## 확인

```bash
curl localhost:8080/healthz
curl localhost:8080/readyz
curl localhost:8080/v1/model   # arm별 모델 버전과 비율
curl -X POST localhost:8080/v1/recommend -H 'content-type: application/json' -d '{
  "reader_id": "<reader_id>", "category": "사회", "size": 20
}'
# 내부 확인용(명세에는 없음)
curl -X POST localhost:8080/v1/rank -H 'content-type: application/json' -d '{
  "request_id": "req-001",
  "reader_id": "<reader_id>",
  "candidates": ["news-...", "news-..."],
  "context": {"request_time": "2026-11-06T12:00:00+09:00", "device": "mobile"},
  "top_k": 3
}'
```

## 설계 메모

- 모델 입력은 일반 8 + `u_emb` 768 + `a_emb` 768 = 1,544열이다. `position`(노출 자리)은 추론 때 알 수 없어 학습과 분포가 달라지므로 피처에서 뺐다(11/29 멘토링).
- 옛 열 모델(`position`을 넣어 학습한 `pctr`·`pctr_xgb` 버전, 1,545열)도 읽는다. `/v1/recommend`는 `serving/matrix.py`의 `LEGACY_FILL`로 `position` 열을 이전과 같은 값 1로 채운다. `/v1/rank`는 이전처럼 요청 후보 순번(1부터)을 넣는다. 그래서 같은 옛 모델이면 추론 서버 이미지만 바꿔도 두 API의 점수·순위가 그대로다. 지금 열 모델은 두 API 모두 `position`을 쓰지 않는다.
- A/B arm마다 모델 열이 달라도 된다(한 arm은 옛 열, 다른 arm은 지금 열). arm 모델의 열로 행렬을 만든다. `/v1/model`의 `legacy_position_arms`가 옛 열 모델을 쓰는 arm이다.
- 모델의 feature 이름·순서가 지금 열도 옛 열(`position` + 지금 열)도 아니면 control은 시작할 때 멈추고, treatment는 실험을 끈다.
- 독자 피처가 전부 없으면 `READER_FEATURES_NOT_FOUND`, 기사 임베딩이 없으면 `ARTICLE_FEATURES_NOT_FOUND`로 `defaulted`에 넣는다.
- `news-[0-9a-f]{32}` 형식이 아닌 후보는 `UNKNOWN_ARTICLE`로 `unscored`에 넣는다. 실제 기사 ID 형식이 바뀌면 `ARTICLE_ID` 정규식을 고친다.
- `features_as_of`는 온라인 store의 피처 기준 시각을 읽을 수 있게 되면 바꾼다. 지금은 `request_time`으로 둔다.
- `context.device`는 현재 피처에 없어서 받기만 하고 쓰지 않는다. `/v1/recommend`에는 없다.
- OpenAPI에는 WAS가 부르는 `/v1/recommend`만 나온다. `/healthz`·`/readyz`·`/v1/model`·`/v1/rank`는 운영·확인용이라 숨겼다.
- 시작할 때 모델이나 Feast 정의(registry)를 못 읽으면 프로세스가 끝난다. 쿠버네티스가 다시 띄우므로 MLflow·GCS가 잠깐 안 돼도 손으로 Pod를 지우지 않아도 된다.
