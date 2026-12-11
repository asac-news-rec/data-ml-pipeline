# data-ml-pipeline
Data pipeline (ingest, clean, features) and ML training

## 현재 구성

- [임시] `dags/collect_interest_readers.py`(#67): 기존 100명 관심사 독자의 HTTPS 행동 수집. Pod 템플릿은 `dags/pod_templates/interest-collector.yaml`, 테스트는 `tests/test_interest_collector.py`입니다. 서버 배포 전입니다.
  - 실제 데이터와 섞이는 범위: 개인화 검증용 합성 데이터의 피처·학습 포함을 의도합니다. 실제 API 경유로 `source=browser`이며 `model_version='simulator'`를 강제하지 않아 `train_include_simulator=false`로 제외되지 않습니다. 스키마는 같지만 학습 데이터 구성과 공통 모델·기사 집계에 영향을 줄 수 있습니다.
  - 대상 목록은 전용 PVC `/collection/cohort/readers.json`에 배포 전에 보관하고 실행별 `/collection/reports/*-state-summary.json` 및 `*-audit.jsonl`과 대조합니다. reader_id 목록 JOIN으로 향후 분석·학습에서 구분할 수 있으며, 자동 제외는 현재 구현하지 않았습니다. 생성·보존·분리 절차는 [운영 문서](docs/interest-collector.md)를 따릅니다.

- `dags/`: Airflow DAG. 연결 확인용 `hello_airflow.py`(#12), 행동 로그 GCS 내보내기 `export_behavior_logs.py`(#14), Feast materialize `materialize_feast.py`(#16), GCS → BigQuery raw 적재 `load_raw.py`(#32), raw → clean 정제 `clean_events.py`(#34), 기사 임베딩 `embed_articles.py`(#36), Feast 원천 표 `build_feast_sources.py`(#38), 매일 학습 `train_pctr.py`(#52)가 있다.
- `transform/`: 정제 코드. `clean_events.py`가 `sql/clean_events.sql`로 `clean.*`을 만든다. `build_feast_sources.py`는 `clean.actions` + `feat.article_*`로 Feast 원천 표 4개를 매시 다시 만든다(SQL `transform/sql/build_feast_sources.sql`, `prepare_sources.py`와 같은 계산).
- `ingest/`: 적재 코드. `load_raw.py`가 GCS 행동 로그를 `raw.served`·`raw.actions`에 넣는다. `embed_articles.py`가 Cloud SQL 새 기사를 multilingual-e5-base로 임베딩해 `feat.article_embedding`·`feat.article_meta`에 넣는다.
- `features/feast/`: Feast 피처 스토어. 로컬(parquet + SQLite), BigQuery 오프라인, GCS registry + Valkey 온라인을 쓴다. 실행 방법은 `features/feast/README.md`.
- `tests/`: `test_export_bounds.py`(unittest). 행동 로그 내보내기 구간 입력과 업로드 → 정리 의존성을 검증한다. `test_load_raw.py`는 raw 적재의 시간 구간·중복 건너뛰기를, `test_clean_events.py`는 정제 범위·표 이름·파티션 필터를 검증한다. 그 밖에 `test_embed_articles.py`·`test_build_feast_sources.py`·`test_build_training_set.py`·`test_train_lgbm.py`·`test_train_pctr_dag.py`(학습·재시작 DAG)·`test_serving_*.py`·`test_recommend.py`·`test_simulate_readers.py`·`test_materialize_feast.py`·`test_hourly_schedules.py`·`test_generate_news.py`가 있다. Airflow를 import하는 테스트는 Airflow 환경에서만 돈다.
- `serving/`: 추론 서버(FastAPI, `POST /v1/rank`). 실행·환경변수는 `serving/README.md`, API 계약은 `serving/openapi.json`.
- `training/`: training set 생성과 LightGBM 학습(`training/README.md`).
- `docs/interest-collector.md`: 관심사 독자 수집 Pod 운영 절차. `collect_interest_readers`는 기본 수동·일시정지이며, 전용 이미지/PVC/Secret 준비 후 1시간 검증부터 실행한다. 실제 서버 배포는 아직 하지 않았다.
- `dags/simulate_readers.py`·`ingest/simulate_readers.py`(#44): [임시] 한 바퀴 시험용 가상 독자 200명의 served·actions 로그를 매시 로깅 서버 내보내기와 같은 경로·줄 형식으로 행동 로그 버킷에 쓴다. 기사는 `feat.article_meta`에서 고르고, actions는 `source=simulator`, served는 `model_version=simulator`로 표시한다. 기본은 켜져 있다(#59): 끌 때는 Variable `simulate_readers_enabled=false`를 넣는다. 실제 독자 로그가 생기면 지운다. 테스트 `tests/test_simulate_readers.py`.
  - 실제 데이터와 섞이는 범위: 가상 독자 `reader_id`는 `uuid5(SIM_NAMESPACE, "reader-<i>")`로 실제 독자와 겹치지 않는다. Feast 피처(`transform/sql/build_feast_sources.sql`)는 모두 `reader_id`별로 계산하므로 실제 독자 피처 값은 바뀌지 않는다. 학습 입력에서 `model_version='simulator'` 행을 기본으로 빼는 조건은 `training/build_training_set.py`에 있다(`train_include_simulator=true`일 때만 넣는다). 운영 집계는 아직 없고, 만들 때 같은 조건으로 뺀다.

## 개발 환경

- Python 3.12. 의존성과 버전은 저장소 루트 `pyproject.toml`과 `uv.lock`으로 고정한다.
- Feast materialize 작업 이미지: `uv sync --frozen --extra airflow-dag`
- 기사 임베딩 작업 이미지: `uv sync --frozen --extra embed` (torch는 CPU 빌드). 모델 `intfloat/multilingual-e5-base`를 이미지에 미리 내려받아 두고 Pod는 `HF_HUB_OFFLINE=1`로 돈다.
- 학습 Job 이미지: `uv sync --frozen --extra train`
- 추론 서버 이미지: `uv sync --frozen --extra serving` (`serving/Dockerfile`)
- lint·테스트 도구는 [미정]이다. 지금은 `python -m unittest discover -s tests -v`로 테스트를 돌린다.

## GCS → BigQuery raw 적재 (`load_raw`)

`dags/load_raw.py`가 매시 작업 이미지(`airflow-dag` 묶음)로 `ingest/load_raw.py`를 실행한다.

- 입력: `export_behavior_logs`가 쓴 `{prefix}/served|actions/interval_start={UTC}/interval_end={UTC}/part-{job_id}.jsonl.gz`.
- 범위: `data_interval_start`가 든 UTC 한 시간과 앞 `raw_load_lookback_hours`(기본 3)시간에 **시작하는** 구간의 파일.
- 출력: `raw.served`(`impression_id`, `request_id`, `served_at`), `raw.actions`(`event_id`, `event_type`, `event_time`, `impression_id`, `event_type` 클러스터링). 두 표 모두 `payload`(줄 전체 JSON), `source_file`, `load_date`, `loaded_at`을 가진다. 열은 청사진 overview.html 인터페이스 규약 ⑤를 따른다.
- `load_date`는 파일 구간 시작의 한국 날짜이고 파티션 열이다.
- 중복 방지: GCS 객체는 덮어쓰지 않으므로 `source_file`이 이미 표에 있으면 건너뛴다. 같은 시간을 다시 돌려도 행이 늘지 않는다. 새 파일은 load job 하나로 넣어 실패하면 아무 행도 남지 않는다.
- 표가 없으면 첫 적재 때 만든다.
- Airflow Variable: `feast_work_image`, `gcp_project_id`, `raw_gcs_bucket`(필수), `raw_gcs_prefix`, `raw_bq_dataset`(기본 `raw`), `raw_load_lookback_hours`.
- 권한: 작업 Pod 서비스 계정에 로그 버킷 객체 나열·읽기, `raw` 데이터셋 쓰기, BigQuery job 실행.

## raw → clean 정제 (`clean_events`)

`dags/clean_events.py`가 같은 시간의 `load_raw`가 끝나길 기다린 뒤 `transform/clean_events.py`를 작업 이미지로 실행한다. 범위는 `load_raw`와 같다(그 시간 + 앞 3시간에 시작한 내보내기 구간).

| 표 | 한 행 | 규칙 |
|---|---|---|
| `clean.served` | impression 1건 | `impression_id`로 중복 제거. 파티션 `served_date`(한국 날짜) |
| `clean.actions` | 행동 1건 | `event_id`(소문자)로 중복 제거, `impression_id`로 served 값을 붙임. 파티션 `event_date` |
| `clean.orphan_actions` | 짝 served가 아직 없는 행동 | 다음 실행마다 다시 보고, 짝이 생기면 `clean.actions`로 옮김 |
| `clean.rejected_actions` | 버린 행동 + 이유 | `fraud_click`: 첫 exposure 시작(없으면 `served_at`) 뒤 0.1초 안의 article_open (11/15 멘토링). `invalid_event`: 계약 밖 값 |

- 쓰기는 모두 MERGE라 같은 시간을 다시 돌려도 행이 늘지 않는다.
- `is_bot`은 봇 기준이 정해지지 않아 모두 false다.
- 열은 청사진 overview.html 인터페이스 규약 ⑤를 따른다. 규약 밖으로 `clean.served.received_at`을 더 둔다(늦게 온 행 찾기).
- 시험: `CLEAN_BQ_DATASET=dev_<이름> CLEAN_TABLE_PREFIX=clean_ RAW_BQ_DATASET=dev_<이름>`로 개인 dataset에 만든다.

## 기사 임베딩 (`embed_articles`)

`dags/embed_articles.py`가 매시 임베딩 작업 이미지로 `ingest/embed_articles.py`를 실행한다.

- 입력: Cloud SQL `public.news_articles`(backend `generate/load_postgres.py`). 접속은 `cloud-sql-proxy`, 비밀번호는 Secret Manager.
- 글: `passage: 제목 부제 요약` (로컬 `article_embedding/embed.py`와 같다). 512토큰을 넘으면 잘린다(MVP 뒤에 다룬다).
- 출력: `feat.article_embedding`(article_id, embedding 768칸·길이 1, model_name, model_version, created_at), `feat.article_meta`(article_id, category, subcategory, tags, publisher_id, published_at, clickbait_score, copied_at). 열은 청사진 overview.html 인터페이스 규약 ⑤를 따르고 `subcategory`를 더 둔다.
- 중복 방지: 같은 모델·버전으로 이미 임베딩한 기사는 건너뛴다. 메타는 `article_id`가 없을 때만 넣는다.
- Airflow Variable: `embed_work_image`, `gcp_project_id`, `embed_db_user`, `embed_db_password_secret`(필수), `embed_db_name`, `feat_bq_dataset`, `embed_model_revision`, `embed_limit`.
- 권한: 작업 Pod 계정에 Secret 읽기, `feat` 쓰기, BigQuery job 실행. DB는 `news_articles` 읽기 전용 계정.

## 뉴스 순위 집계 (`build_news_rankings`)

**[현재 코드 / 운영 배포 전]** 이 저장소는 순위 작업을 실행하는
`dags/build_news_rakings_airflow.py`와 `dags/pod_templates/news-rankings.yaml`을 관리합니다.
집계 로직·작업 이미지·DB 테스트는 backend 저장소의 `ranking/` 소유입니다.
실행·빌드·검증의 상세 안내는 `backend/ranking/README.md`를 참고합니다.

DAG는 5분마다 KubernetesPodOperator로 백엔드 집계 이미지를 실행합니다.
실행 명령은 `python -m ranking.build_news_rankings --snapshot-at <기준 시각>`입니다.
`popular`는 최근 24시간 조회 독자 수, `likes`는 최근 24시간에 등록되어 유지 중인
좋아요 수, `trending`은 최근 5분 조회 횟수입니다.
집계 구간은 시작 포함·끝 제외이며 기준 시각은 `data_interval_end`로 고정합니다.
수동 실행은 고정된 `dag_run.run_after`를 직전 5분 경계로 내립니다.

Pod 기본 계정·DB 환경변수·CPU·메모리는 YAML에 있습니다.
DAG가 YAML을 dict로 읽어 전달하면 Airflow가 내부 Variable을 실행 시 렌더링합니다.
`RANKING_WORK_NAMESPACE`와 `RANKING_WORK_SERVICE_ACCOUNT`를 설정하면 YAML의
기본값 `airflow`, `airflow-task`보다 우선합니다.

| Airflow Variable | 값 |
| --- | --- |
| `ranking_work_image` | backend에서 빌드·업로드한 집계 이미지 전체 주소·태그 또는 digest (필수) |
| `ranking_db_user` | 집계용 PostgreSQL 계정 (필수) |
| `ranking_db_password_secret` | 그 계정 비밀번호의 Secret 전체 버전 경로 (필수) |
| `ranking_db_host` | 기본 `cloud-sql-proxy` |
| `ranking_db_port` | 기본 `5432` |
| `ranking_db_name` | 기본 `newsdb` |

운영 테이블·DB 권한과 Pod의 Workload Identity·Secret 읽기 권한이 필요합니다.
DAG는 처음에 일시 정지 상태로 등록됩니다.
코드 이동 전 이미지는 `transform.build_news_rankings`를 실행하므로 새 DAG와 혼용하지 않습니다.
DAG를 정지한 상태에서 backend의 새 이미지와 DAG·Variable을 함께 반영하고,
수동 실행 결과를 확인한 뒤 활성화합니다. 롤백도 실행 명령과 이미지 주소를 함께 되돌립니다.

이 저장소에서는 DAG·Pod 구성만 검증합니다.

```bash
python -m unittest discover -s tests -p test_news_rankings_dag.py -v
```

## 행동 로그 GCS 내보내기

`dags/export_behavior_logs.py`는 PostgreSQL에 커밋된 행동 로그를 GCS에
gzip JSONL과 manifest로 저장합니다. PostgreSQL 수신 시각(`received_at`) 기준으로
UTC 구간의 시작은 포함하고 끝은 제외합니다. 별도 태스크는 내보내기가 확인된
PostgreSQL 레코드를 기존 보관 정책에 따라 정리합니다.

### Airflow 실행 환경

- [프런트엔드 #38의 머지 커밋](https://github.com/asac-news-rec/frontend/commit/8bacd79cef622b67aef9cc18ee9bae7bcdfce75c)에서
  `services/logging-server/logging_service/`를 태스크 실행 이미지의 Python 경로에
  포함합니다. 패키지 내 SQL 파일도 함께 포함합니다. 같은 이미지에
  `psycopg[binary]==3.3.8`과 `google-cloud-storage==3.17.1`을 설치합니다.
- 태스크에 `LOGGING_DATABASE_URL`을 Secret으로 주입하고 `GCS_BUCKET`,
  `GOOGLE_CLOUD_PROJECT`, 필요 시 `GCS_PREFIX`를 설정합니다. 태스크에서
  PostgreSQL에 연결할 수 있어야 하며 로깅 API가 스키마를 먼저 초기화해야 합니다.
- 태스크의 서비스 계정이 Workload Identity와 ADC로 대상 버킷에 접근하도록
  구성합니다. 업로드, 응답 유실 후 검증, 삭제 후속 처리에 객체 생성·읽기·삭제
  권한이 필요합니다. [인프라 요청 #37](https://github.com/asac-news-rec/infra/issues/37)

### 검증과 활성화

Airflow가 설치된 환경에서 `python -m unittest discover -s tests -v`로 구간 입력과
업로드 → 정리 의존성을 검증합니다. 실제 PostgreSQL·GCS 내보내기는 아래 순서로 확인합니다.

1. Airflow의 DAG import 오류를 확인하고 `export_behavior_logs`가 등록되었는지 확인합니다.
2. 검증 환경에서 로그가 들어 있는 UTC 구간을 수동 실행 설정에 넣습니다.
   예시는 `{"interval_start":"2026-11-16T00:00:00Z","interval_end":"2026-11-16T00:05:00Z"}`입니다.
3. `upload`와 `prune_postgresql` 상태를 확인합니다. 해당 구간 경로에 gzip JSONL과
   manifest가 생성되고 같은 구간 재실행에서 중복 객체가 생기지 않는지 확인합니다.

자동 실행을 시작할 때 DAG 파서에 `BEHAVIOR_EXPORT_CRON`(UTC)과
`BEHAVIOR_EXPORT_START`(UTC ISO 8601)를 함께 설정합니다. DAG는 처음에 일시
정지 상태로 등록됩니다. `catchup=True`이므로 처리할 첫 데이터 구간에 맞춰
시작 시각을 정한 뒤 활성화합니다.

수동 입력은 두 경계를 함께 요구하며 시간대, 밀리초 정렬, `start < end`를
검증합니다. 잘못된 입력은 `AirflowFailException`으로 재시도 없이 실패합니다.
오프셋이 있는 값은 UTC로 정규화합니다. `upload` 성공 후에만 `prune_postgresql`을 실행합니다.

이미지의 `PostgresStore.prune_exported_records()`는 `uploaded` 상태와 GCS generation
receipt가 있는 작업에 포함된 레코드만 정리하고, 수신·발생 시각 모두 24시간이 지난
행을 대상으로 합니다. 작업 ID와 객체명·receipt는 보존합니다.
`Exporter.flush()`는 데이터와 manifest 저장 뒤 작업을 uploaded로 표시합니다.
일부 업로드 후 실패하면 고정된 객체명·내용으로 재시도하며, `GCSSink.put()`은
generation 조건부 생성과 기존 내용 비교로 중복·충돌을 검사합니다.
구간은 발생 시각이 아닌 `received_at` 기준이므로 발생 시각만 늦은 이벤트는 실제
수신 시각이 속한 구간에 포함됩니다. 원래 발생 시각은 JSONL 레코드에 유지하며
객체 경로는 수신 구간을 사용합니다.
다만 `received_at`이 이미 내보낸 과거 구간에 속하는 레코드가 내보내기 조회 이후
커밋되는 경우, 다음 구간의 필터로는 수집되지 않습니다. `catchup=True`도 성공한
구간을 자동 재실행하지 않으므로 해당 과거 구간을 같은 경계로 수동 재실행해야 합니다.
재실행 시 `prepare_exports()`는 `export_members`에 없는 레코드만 새 작업으로 만들고,
기존 미완료 작업은 저장된 객체명과 내용으로 재시도합니다. 이미 완료된 작업은
다시 업로드하지 않으며, 추가 레코드는 별도 객체와 manifest로 저장합니다.

## 에이전트 하네스

AI 코딩 도구가 이 저장소에서 일할 때 따르는 규칙은 `AGENTS.md`에
있고, 사람용 협업 규칙은 `CONTRIBUTING.md`에 있습니다.
이 규칙들은 우리 [infra](https://github.com/asac-news-rec/infra) 레포의 하네스를 가져와
이 레포에 맞게 줄이고 수정한 것입니다 (경량 구성: 상세 가이드 폴더 `.claude/docs/`는 아직 넣지 않음).

## 뉴스 생성 DAG

[현재] `dags/generate_news.py`는 KubernetesPodOperator로 생성기 Pod를 실행합니다.
Pod 설정은 함께 동기화되는 `dags/pod_templates/news-generator.yaml`에서 읽습니다.
생성기 소스·CSV·패키지는 백엔드 저장소에서 빌드한 이미지에 포함됩니다.

### 실행 설정

| 항목 | 현재 값 |
| --- | --- |
| 일정 | 한국 시간 기준 5분마다 (`*/5 * * * *`) |
| 생성 건수 | 실행당 기사 1건 |
| 썸네일 | 보관 백업의 누적 기사 수 기준 10건당 1장 |
| 동시 실행 | `max_active_runs=1` |
| 재시도 | 최대 2회, 간격 5분 |
| 과거 예약 자동 실행 | `catchup=False` |
| 최초 등록 | 일시 중지 (`is_paused_upon_creation=True`) |
| 실행 제한 | 태스크당 1시간 |
| Namespace | `airflow` |
| Kubernetes 서비스 계정 | `airflow-task` |
| 생성기 컨테이너 이름 | `base` |
| PVC | `news-output` (2Gi, ReadWriteOnce) |
| 마운트·출력 경로 | `/mnt/news-output` |
| 기사 모델 | Airflow Variable `generator_text_model` |
| 이미지 모델 | Airflow Variable `generator_image_model` |
| 기사 temperature | Airflow Variable `generator_temperature` (초기 권장값 `1.2`) |

배치 날짜는 예약 실행의 `data_interval_end`를 한국 시간으로 변환해 사용합니다.
수동 실행에서 이 값이 없거나 null이면 해당 DagRun의 고정된 `run_after`를 사용합니다.
현재 시각을 다시 계산하지 않으므로 재시도·동일 DagRun Clear에서도 배치 날짜가 유지됩니다.
실행 ID는 DAG ID와 Airflow `run_id`를 연결해 전달하므로 같은 태스크의 재시도에서는
같은 날짜·실행 ID로 백업을 재사용합니다. JSONL에 같은 `generation.run_id`와 순번의
기사가 있으면 기사·이미지 생성 API를 다시 호출하지 않고 GCS 확인과 DB UPSERT를 재시도합니다.
DB의 동일 기사 ID는 UPDATE하므로 중복 INSERT하지 않습니다. 해당 순번이 저장되기 전에
실패했거나 백업이 7일 정책·수동 삭제·PVC 교체로 없어졌다면 새 기사 생성과 API 호출이 발생할 수
있습니다. Clear도 같은 DagRun일 때만 이 조건을 따르며 새로 트리거한 DagRun은 별도 생성 작업입니다.
작업이 끝나면 Pod는 삭제되지만 PVC 파일은 유지됩니다.

### 이미지 버전 Airflow Variable 반영

[현재 코드 / 운영 전환 전] 생성기 이미지 주소는 Airflow Variable
`generator_work_image`에서 실행 시 읽습니다. DAG에 이미지 태그를 직접 적지 않습니다.
Pod YAML은 실행 계정·환경변수·볼륨 등의 병합용 템플릿이며 `image` 값을 두지 않습니다.
최종 Pod에는 `image="{{ var.value.generator_work_image }}"`를 렌더링한 값이 적용됩니다.
Variable이 없으면 Pod 생성 전 템플릿 렌더링이 실패하며 이전 이미지로 자동 대체하지 않습니다.

**최초 전환:** 변경한 DAG를 운영에 반영하기 전에, 운영 Airflow의 Variables에
`generator_work_image`를 등록합니다. 기존 DAG에 지정돼 있던 이미지 주소를 유지하는 예는 다음과 같습니다.

```bash
airflow variables set generator_work_image \
  'asia-northeast3-docker.pkg.dev/final-project-513508/news-rec/news-generator:f1bc3d2d44b32f192ac7486fc0a2f0e8336fa412'
```

위 명령은 운영 Airflow 환경에서 실행합니다. UI의 Variables에서 같은 키와 값을
등록해도 됩니다. 이후 이번 DAG 변경을 이슈·연결 브랜치·PR 절차로 반영하고,
운영 DAG 동기화와 수동 실행 결과를 확인합니다. 실제 운영 Variable 등록은 별도 작업입니다.

**이후 이미지 교체:** 백엔드 생성기 CD는 이미지 빌드·검사·Artifact Registry
업로드까지 수행합니다. pipeline 저장소의 이슈·PR이나 Airflow Variable을 자동 변경하지 않습니다.
`PIPELINE_REPO_TOKEN`은 필요하지 않습니다.

1. 백엔드 Actions → generator-cd → 성공한 실행 → Summary의 전체 이미지 주소를 복사합니다.
2. 운영 Airflow의 `generator_work_image` 값을 해당 주소로 변경합니다.
3. 이후 새 태스크가 생성한 Pod의 이미지와 생성·적재 결과를 확인합니다.

이미지 주소만 바꾸는 경우 DAG 파일·Pod YAML 수정과 그 변경을 위한 pipeline PR은 필요하지 않습니다.
Python·SQL·Dockerfile 등 실제 생성기 소스가 바뀌면 해당 소스 저장소의 이슈·PR 절차는 유지합니다.
새 주소는 커밋 SHA 태그 또는 digest로 지정합니다. 실행 중인 Pod의 이미지는 바뀌지 않습니다.

UI/CLI로 Airflow 설정 DB에 등록하는 방식 기준입니다. `AIRFLOW_VAR_GENERATOR_WORK_IMAGE`로
주입한 값은 UI/CLI 값보다 우선할 수 있으므로 기존 환경변수 주입 여부도 확인합니다.
환경변수로 관리한다면 그 변경을 적용할 Airflow 구성요소의 재시작·배포가 필요할 수 있습니다.
최초 등록한 DAG는 일시 중지 상태이므로 인프라 준비와 실행 검증 후 활성화합니다.

### 모델·temperature Airflow Variable 반영

[현재 코드 / 운영 반영 필요] 모델명과 기사 생성 temperature는 실행할 때 Variables에서
읽어 `--text-model`, `--image-model`, `--temperature`로 전달합니다. 다음 명령은 운영
Airflow 환경에서 실행하며, UI의 Variables에서 같은 키를 등록·수정해도 됩니다.

```bash
airflow variables set generator_text_model 'google/gemini-2.5-flash'
airflow variables set generator_image_model 'black-forest-labs/flux.2-klein-4b'
airflow variables set generator_temperature '1.2'
```

위 모델 ID는 기존 설정 예시입니다. 기사 모델은 JSON Schema 구조화 출력을,
이미지 모델은 생성기가 사용하는 Images API의 요청·응답 형식을 지원해야 합니다.
temperature는 기사 생성에만 적용하며 생성기가 0~2의 유한한 숫자인지 검사합니다.
세 Variable 중 하나라도 없으면 Pod 생성 전 템플릿 렌더링이 실패합니다.

최초 전환 순서는 새 `--temperature` 인자를 지원하는 백엔드 생성기 이미지 빌드·업로드,
`generator_work_image` 교체, 위 세 Variable 등록, 이 DAG 배포입니다. 이전 생성기
이미지는 새 인자를 지원하지 않으므로 이미지 교체를 DAG 배포보다 먼저 완료합니다.
이후 모델·temperature만 바꿀 때는 Variable 값만 수정하면 다음 작업부터 적용되며
이미지 빌드·DAG 재배포는 필요하지 않습니다. 실행 중인 Pod와 저장된 기사는 바뀌지 않습니다.
`AIRFLOW_VAR_GENERATOR_*` 환경변수로도 주입 중이라면 설정 우선순위를 확인합니다.

실험 결과 비교는 새 DagRun으로 수행합니다. 같은 DagRun을 재시도·Clear하면 기존
JSONL 기사를 재사용할 수 있습니다. 설정 롤백은 이전 Variable 값으로 복원하며,
`--temperature` 지원 전 이미지로 되돌릴 때는 DAG부터 이전 버전으로 복원합니다.
새 클라우드 리소스는 만들지 않으며 모델에 따라 OpenRouter 사용료가 달라질 수 있습니다.

### Secret·GCS·DB 연결

비밀값 자체를 YAML에 넣지 않습니다. 생성기가 Workload Identity/ADC 인증으로
아래 Secret Manager 버전 경로를 Google SDK에서 조회합니다.

| 환경변수 | 값 |
| --- | --- |
| `OPENROUTER_API_KEY_SECRET` | `projects/final-project-513508/secrets/openrouter-api-key/versions/latest` |
| `PGPASSWORD_SECRET` | `projects/final-project-513508/secrets/news-db-password/versions/latest` |
| `PGHOST` | `cloud-sql-proxy` |
| `PGPORT` | `5432` |
| `PGDATABASE` | `newsdb` |
| `PGUSER` | `news_app` |
| `THUMBNAIL_BUCKET` | `final-project-513508-news-thumbnails` |
| DAG의 `IMAGE_BASE_URL` | `https://storage.googleapis.com/final-project-513508-news-thumbnails/images` |

Pod는 같은 `airflow` namespace의 공유 Cloud SQL Proxy Service를 사용합니다.
생성기 Pod 안에 별도 Proxy 사이드카는 없습니다. Cloud SQL 접속 IAM 권한은 공유
Proxy 실행 계정이 사용하며, 생성기는 DB 비밀번호와 기사 적재 권한이 있는 DB 계정을 사용합니다.
기사 테이블은 사전에 준비되어 있어야 합니다.

썸네일은 PVC에 저장한 뒤 GCS의 `images/YYYY-MM-DD/images/<기사ID>.png`로 업로드합니다.
이미지가 없는 기사의 `image_url`은 null일 수 있습니다. 업로드된 URL을 Cloud SQL에 적재하며,
재시도에서 같은 객체가 있으면 내용을 확인하고 재사용합니다.

[현재: 인프라 담당자의 11월 20일 이슈 #59 회신 기준] `openrouter-api-key` 등록과
GCP 서비스 계정 `airflow`의 두 Secret 읽기 권한, 썸네일 버킷 `images/` 아래 객체 생성·읽기
권한 설정은 완료됐습니다. PVC 이름·용량은 확정됐지만 생성은 클러스터 가동 시 적용 예정입니다.
`airflow/airflow-task`와 GCP 계정 `airflow`의 연결도 인프라 적용이 필요합니다.
실제 Pod의 Secret 조회·GCS 업로드·DB 적재 성공을 확인한 상태는 아닙니다.
관련 요청: https://github.com/asac-news-rec/infra/issues/59

### 백업 보관

생성기는 정상 생성·업로드·DB 저장 후 한국 시간 기준 오늘 포함 최근 7일의 날짜 폴더만
보관합니다. 기간이 지난 PVC 폴더의 JSONL·PNG를 함께 삭제하고 삭제 경로를 로그에 남깁니다.
GCS 이미지와 DB 기사는 삭제하지 않습니다. 정리 실패는 경고로 표시하고 생성 성공은 유지합니다.
실행이 중지된 동안에는 정리하지 않으며 다음 성공 실행에서 정리합니다.

과거 날짜를 수동 지정해 보관 범위를 벗어나면 생성 성공 직후 그 백업도 삭제됩니다.
백업 삭제는 썸네일 순번의 집계 기준을 바꿀 수 있습니다. 예를 들어 29건 중 3건의 백업을
삭제하면 다음 썸네일은 신규 1건째가 아니라 신규 4건째에 생성됩니다.

### 검증 및 운영

커밋 전 Python 문법과 공백 오류를 확인합니다.

```bash
python -m py_compile dags/generate_news.py
git diff --check
```

Airflow와 Kubernetes provider가 설치된 환경에서는 다음으로 실제 DAG를 import하고
날짜 인자를 렌더링합니다. 예약 실행, 수동 실행의 null·누락 값, 한국 날짜 경계,
같은 실행의 재시도·Clear 인자 유지, Variable별 이미지·모델·temperature 변경과 누락 오류, 최종 Pod 설정을
외부 API·클러스터 접속 없이 검사합니다.

```bash
python -m unittest discover -s tests -p test_generate_news.py
```

실제 Airflow 환경에는 `airflow.sdk`를 지원하는 버전과
`apache-airflow-providers-cncf-kubernetes`가 필요합니다. 로컬 개발용 의존성 파일을
올리는 것만으로 인프라의 Airflow 이미지에 패키지가 설치되지는 않습니다.
Airflow 환경에서 다음 명령으로 DAG 로드 상태를 확인합니다.

```bash
airflow dags list-import-errors
airflow dags list
```

클러스터 가동 후 PVC Bound 상태, 실행 계정 연결, 스케줄러의 Pod 생성·조회·로그·삭제 권한,
공유 Proxy 상태와 DB 계정의 INSERT·UPDATE 권한을 확인합니다.
일시 중지 상태에서 수동으로 1건을 생성해 JSONL·DB 적재와 재시도 시 기사 재사용을 검증합니다.
썸네일은 10건마다 생성되므로 첫 1건에 PNG가 없는 것은 정상입니다. 썸네일 생성 대상까지
누적 실행한 뒤 GCS 업로드와 화면의 이미지 표시를 확인하고 예약 실행을 활성화합니다.

장애 시 DAG를 일시 중지하고 운영 Airflow의 `generator_work_image`를 이전에 검증한
이미지 주소로 되돌린 뒤 수동 실행으로 확인합니다. 이미 삭제한 PVC 파일은 이미지 롤백으로 복구되지 않습니다.
OpenRouter 사용료와 이미지 저장·전송 비용은 실행 주기와 생성 건수에 따라 발생합니다.

### 로컬 검증 파일과 커밋 범위

로컬 Airflow용 Compose·설정·로그와 개발용 `pyproject.toml`·`uv.lock`은 이 뉴스 생성 DAG
배포에 포함하지 않으며 개인 저장소의 `.git/info/exclude`로 제외합니다. 파일은 PC에 유지됩니다.
공유 `.gitignore`에서는 `pyproject.toml`·`uv.lock`·설정 디렉터리를 차단하지 않습니다.
`dags/hello_airflow.py`는 기존 연결 확인 DAG이므로 이번 뉴스 생성 PR에 로컬 실험 변경을
함께 넣지 않습니다. 이미 추적 중인 파일은 `.gitignore`로 제외되지 않으므로 파일을 지정해 추가합니다.

이슈 연결 브랜치를 준비한 뒤 이번 배포 파일만 스테이징합니다.

```bash
git add README.md dags/generate_news.py dags/pod_templates/news-generator.yaml tests/test_generate_news.py
git diff --cached --stat
git diff --cached --check
```

## 네이버 실제 뉴스 수집 (`collect_naver_news_postgres`)

**[현재 코드 / 동시 처리 운영 배포 전]** `dags/collect_naver_news_postgres.py`는 `@task.kubernetes`로
backend의 수집기 이미지를 실행합니다. 실행 명령은 `python -m generate.collect_naver`이며,
수집 로직·분류 JSON·작업 이미지·의존성은 backend의 `generate/`와 루트 uv 설정에서 관리합니다.
별도 개발 폴더 `news_crawling`은 실행에 필요하지 않습니다.

| Airflow Variable | 용도 |
| --- | --- |
| `news_collector_postgres_image` | backend `generate/Dockerfile.naver`로 빌드·업로드한 전체 이미지 주소 또는 digest |
| `generator_text_model` | 기존 `generate_news`와 공유하는 OpenRouter 텍스트 모델 ID |
| `generator_temperature` | 기존 `generate_news`와 공유하는 temperature |
| `news_collector_min_interval_minutes` | 무작위 대기 최소 분, 기본 30 (30 미만 불가) |
| `news_collector_max_interval_minutes` | 무작위 대기 최대 분, 기본 45 (최소 이상) |
| `news_collector_max_articles` | 회당 최대 작업 수, 기본 250 |
| `news_collector_time_budget_seconds` | DB·목록·기사 처리 시간 예산, 기본 1200초 |
| `news_collector_workers` | 기사 동시 작업 수, 기본 1, 허용 1~8. 같은 이미지에서 1 → 2 → 4 비교 |
| `news_collector_shutdown_grace_seconds` | 예산 소진·중단 이후 진행 중 작업 종료 유예, 기본 180초, 허용 1~900 |
| `news_collector_max_attempts` | 새 기사 작업의 최대 시도 횟수, 기본 5 (최초 포함) |
| `news_collector_discard_previous_unfinished` | 이전 회차 미완료 작업 정리, 기본 true |
| `news_collector_min_delay_seconds` | 네이버 요청 최소 간격, 기본 2초 |
| `news_collector_max_delay_seconds` | 네이버 요청 최대 간격, 기본 5초 |
| `news_collector_completed_retention_days` | 완료 작업 기록 보관일, 기본 7일 (뉴스 자체 보존) |

기존 LocalExecutor를 유지하며 `airflow` namespace의 `airflow-task` 계정과 기존 Secret Manager
참조·`cloud-sql-proxy:5432`를 재사용합니다. PVC·Pod YAML은 사용하지 않고 설정은 Python 객체로 정의합니다.
기사·대기열·재시도·중단 시각은 PostgreSQL에, 이미지 주소는 네이버 원본 URL로 저장합니다.
DB 테이블·컬럼·인덱스·권한 준비는 infra 소유이며 SQL은 이 저장소에 복사하지 않습니다.

모델과 temperature는 기존 생성기의 Variable을 직접 읽어 `--text-model`, `--temperature`로
전달합니다. 별도 `news_collector_text_model`에 값을 복사하지 않습니다. 수집기 이미지 주소는
`news_collector_postgres_image`로 별도 관리합니다. 환경변수로 설정하면 각각
`AIRFLOW_VAR_GENERATOR_TEXT_MODEL`, `AIRFLOW_VAR_GENERATOR_TEMPERATURE`,
`AIRFLOW_VAR_NEWS_COLLECTOR_POSTGRES_IMAGE`를 사용합니다. 코드 배포 후 이 세 설정을 바꾸면
다음 실행에 반영되며, 실행 중인 Pod의 설정은 바뀌지 않습니다. temperature 인자를 지원하는
새 수집기 이미지를 먼저 업로드하고 변경한 DAG를 반영합니다. 이번 DAG는 `--workers`와
`--shutdown-grace-seconds`를 전달하므로 두 인자를 지원하는 새 이미지와 함께 전환해야 합니다.
이전 이미지를 등록한 채 새 DAG만 활성화하면 실행 인자 오류로 실패합니다.

새 DAG는 최초 등록 시 일시 중지됩니다. 기존 `generate_news`를 중지하고 실행 중인 작업이 끝난 뒤
DB와 수집기 이미지·설정을 확인하고 활성화합니다. 실행 중·대기 중인 DagRun이 없다면 수동 실행을
요청해 검증합니다. Airflow 3.2.2에서는 Pause 상태에서 trigger해도 대기만 합니다.
기존 DAG 파일은 유지합니다.
**[현재 코드 / #82 운영 반영 전]** 기반 스케줄은 30분 DeltaTriggerTimetable을 사용합니다. 이전 DagRun이 끝나면
다음 회차가 시작되며 plan_collection_time → wait_for_collection → collect_and_store 순서로 진행합니다.
기반 트리거와 실제 수집 전 무작위 대기는 별개입니다. 각 회차는 30분 이상 대기하므로 정상 완료 시에는
기반 트리거 간격도 이미 지나 있어 다음 회차를 곧 시작할 수 있습니다. 기반 스케줄은 임의의 짧은 값으로
바꾸지 않으며 대기 범위는 기존 Airflow Variable로 조정합니다.

기존 CronTriggerTimetable은 실행 구간의 시작과 끝이 같은 시각입니다. 이를 @continuous로 바로
전환하면 마지막 구간 끝이 다음 실행의 논리 시각이 되어 기존 기록과 충돌할 수 있습니다.
DeltaTriggerTimetable은 다음 지점으로 전진하므로 기존 DagRun 삭제·수정 없이 전환합니다.
스케줄러의 run already exists; skipping dagrun creation이 반복된다면 30~45분 대기 상태가 아니라
새 DagRun 생성 실패입니다. 이는 #82 스케줄 변경의 배경이며, 이번 동시 처리 전환에는
새 수집기 이미지와 DAG를 함께 반영합니다.
회차 시작 시각에서 기본 30~45분 뒤를 무작위 목표 시각으로 정하고, 같은 run_id의 재시도에서도
목표를 유지합니다. 최초 활성화·수동 실행도 30~45분 대기합니다. 실제 수집 간격에는 이전 수집의
처리 시간과 플랫폼 준비 시간도 포함됩니다. 최소 대기 시간을 지키며 정각 기준 jitter로 30분 미만
간격이 생기는 방식을 사용하지 않습니다.

wait_for_collection은 DateTimeSensorAsync로 deferred 상태가 되어 worker 슬롯을 반환합니다.
대기 중 collector Pod가 보이지 않는 것이 정상이며 기존 triggerer를 사용합니다. 별도 플러그인,
Airflow 서버 이미지·Helm 변경은 필요하지 않습니다. max_active_runs=1, catchup=False를 유지하고
동일 회차의 태스크 재시도는 최대 2회·5분 간격입니다. 대기 범위가 잘못되면 수집 요청 전에 실패합니다.
모든 선택 설정은 Variable이 없으면 표의 기본값을 사용하며 AIRFLOW_VAR_ 접두사와 대문자 이름의
환경변수로도 지정할 수 있습니다. 실행 중인 Pod의 값은 변경하지 않습니다.

수집기는 새 회차에서 이전 pending·retry·임대 만료 processing을 정리하고, 같은 회차 재시도에서는
본문·AI 체크포인트를 유지합니다. 최종 뉴스·유효한 작업 임대·dead 원본 ID·서비스 cooldown은 보존합니다.
기본 250개 작업 또는 1200초 예산에 도달하면 새 작업을 시작하지 않습니다. 기사 작업은
`news_collector_workers`개까지 실행하며, 각 작업자가 DB 연결·HTTP 세션을 분리하고 네이버 요청 제한과
서비스 중단 신호를 공유합니다. DAG 실행 수는 여전히 하나이며, Pod를 여러 개 만드는 방식이 아닙니다.

예산 소진·중단 시 신규 요청을 멈추고 이미 진행 중인 작업의 완료·체크포인트 저장을 시도합니다.
기본 종료 유예는 180초입니다. 실행 중인 스레드를 `Future.cancel()`로 종료할 수 없으므로,
DAG 래퍼는 **수집 예산 + 종료 유예 + 준비 여유 120초**를 자식 프로세스 실행 상한으로 설정합니다.
기본 상한은 1500초(25분)이며 Secret Manager 등 프로세스 시작 준비도 포함합니다. 상한에 도달하면
`subprocess.run(timeout=...)`가 자식을 강제 종료·회수하고 `TimeoutExpired`를 Airflow 실패로 전파합니다.
유예 시간은 collector 안의 정상 종료 절차이며, 래퍼의 timeout 자체가 SIGTERM 유예를 주는 것은 아닙니다.
Pod 준비 상한 600초와 task 전체 상한 3600초를 고려해 래퍼 상한은 3000초 이하여야 합니다.
범위를 벗어난 worker·유예·예산 조합은 자식 실행 전에 거부합니다.

강제 종료 직전의 미저장 AI 응답은 재호출될 수 있지만, DB의 최종 기사 저장·작업 완료 트랜잭션과
원본 ID 제약으로 중복 적재를 막습니다. 같은 회차 재시도는 남은 체크포인트를 활용합니다. 처리하지 않은 기사의 영구 보관을 보장하지 않는 현재 목록 중심
정책이며, 정리 후에도 목록에 다시 등장한 기사는 재등록될 수 있습니다.
max_active_runs=1은 서로 다른 DAG 사이의 실행을 막지 않으므로 기존 가상 생성기와 동시에 활성화하지 않습니다.


### 수집기 배포와 운영 전환

**[현재 코드 / 운영 반영 전]** `.github/workflows/naver-dag-ci.yml`은 Airflow 3.2.2와
Kubernetes provider 10.17.1·standard provider 1.13.1로 수집 DAG의 로딩·설정 렌더링·실제 Pod 구성과 기존 생성기 DAG
회귀 검사를 실행합니다. 클러스터·뉴스·AI·DB에는 접속하지 않습니다.

배포는 수집기 이미지 업로드와 DAG 반영 두 단계입니다. 현재 infra의
`helm/airflow/values.yaml`은 이 저장소 main의 `dags/`를 GitSync하므로 변경한 DAG를 main에
반영하면 됩니다. 이 변경에 Airflow 서버 이미지 재빌드나 Helm 재설치는 필요하지 않습니다.

1. backend의 수집기 변경을 main에 반영하고 `naver-collector-ci` 성공을 확인합니다.
2. backend Actions → `naver-collector-cd` → Run workflow → main에서 실행하고 Summary의
   `news-collector:<SHA>` 전체 주소를 복사합니다. `generator-cd`·`ranking-cd` 주소를 사용하지 않습니다.
3. 기존 DB 컬럼·테이블·UNIQUE 인덱스·news_app 권한을 재사용합니다. 이번 변경의 DDL 추가는 없습니다.
4. collector DAG를 Pause하고 기존 실행 종료를 확인한 후 새 이미지·설정을 등록합니다.
   이 저장소의 #80 DAG 변경을 main에 반영하고 GitSync·파싱 완료를 확인한 뒤 Unpause합니다.
5. 아래 명령을 배스천에서 실행합니다. 스케줄러 Pod 이름이 바뀌었다면 조회한 이름을 사용합니다.

```bash
kubectl -n airflow get pods
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags list-import-errors
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags list
```

새 DAG는 `collect_naver_news_postgres`입니다. import 오류가 없어야 합니다.
이미 운영 중인 수집기를 교체할 때는 아래 명령으로 먼저 Pause하고, running 실행이 종료된 것을
확인한 뒤 이미지·설정을 바꿉니다. Pause가 실행 중 작업을 강제 종료하지는 않습니다.

```bash
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags pause collect_naver_news_postgres -y
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags list-runs collect_naver_news_postgres --state running
```

 다음 명령의
이미지 자리에는 앞에서 복사한 **실제 수집기 주소**를 넣습니다. 모델·temperature는 기존 값을 조회하며
새 값으로 덮어쓰거나 별도 Variable에 복사하지 않습니다.

```bash
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- \
  airflow variables set news_collector_postgres_image '<naver-collector-cd Summary의 전체 이미지 주소>'
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables get generator_text_model
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables get generator_temperature
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_min_interval_minutes 30
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_max_interval_minutes 45
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_max_articles 250
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_time_budget_seconds 1200
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_workers 1
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_shutdown_grace_seconds 180
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_max_attempts 5
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow variables set news_collector_discard_previous_unfinished true
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags pause generate_news -y
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags list-runs generate_news --state running
```

새 이미지·DAG·설정은 Pause 상태에서 함께 전환합니다. 먼저 `workers=1`로 계측 기준을 확인하고,
같은 이미지의 `news_collector_workers`만 2로 바꾸어 다음 회차를 비교합니다. 모델·temperature·요청 간격·
회당 한도는 비교 중 고정합니다. 처리량 개선과 오류·429·DB 연결·Pod CPU·메모리 결과를 확인한 뒤
4를 검토하며, 문제가 있으면 1로 복원합니다. 이미 실행 중인 Pod에는 새 값이 적용되지 않습니다.
동시 작업 수 증가로 시간 예산 내 처리 건수가 늘면 OpenRouter 총 비용도 늘 수 있습니다.

기존 실행이 없음을 확인한 후 활성화합니다. 활성화 후 이미 running/queued가 있으면
추가 trigger 없이 그 실행을 확인합니다. 없다면 아래 trigger로 즉시 한 번 실행합니다.

```bash
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags unpause collect_naver_news_postgres -y
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags list-runs collect_naver_news_postgres
# 위 조회에서 running/queued가 없을 때만 실행합니다.
kubectl -n airflow exec airflow-scheduler-0 -c scheduler -- airflow dags trigger collect_naver_news_postgres
kubectl -n airflow get pods -l dag_id=collect_naver_news_postgres
# Pod가 Running일 때 실시간 로그를 확인합니다. Ctrl+C는 로그 보기만 종료합니다.
kubectl -n airflow logs -f -l dag_id=collect_naver_news_postgres -c base --tail=100
```

대기 중에는 wait_for_collection의 deferred 상태와 plan_collection_time 로그의 목표 시각을 확인합니다.
수집 완료 시 Pod는 삭제됩니다. 이후 로그는 Airflow 화면의 collect_and_store → Logs에서 확인합니다.
Airflow의 success와 함께 아래 newsdb 결과를 확인합니다. 기사별 오류·cooldown을 DB에 기록하고
정상 종료할 수 있으므로 success만으로 실제 저장 성공을 판단하지 않습니다.

```sql
SELECT updated_at, metadata AS last_run
FROM public.news_collector_state
WHERE service = 'collector';

SELECT service, blocked_until, status_code, reason
FROM public.news_collector_state
WHERE blocked_until > CURRENT_TIMESTAMP;

SELECT title, publisher, category, subcategory, published_at, source_article_id
FROM public.news_articles
WHERE source = 'naver'
ORDER BY published_at DESC
LIMIT 10;
```

`last_run.status`, `settings`, `discarded_jobs`, `stop_reason`, `elapsed_seconds`, `inserted`,
`job_errors`, `listing_errors`와 단계별 측정 요약을 확인합니다. 개별 JSON 로그는
Cloud Logging에서 실행 ID·기사 ID로 조회하고, 로그 기반 측정항목·Monitoring 대시보드는 Infra가
별도로 적용합니다. 동시 처리 때문에 기사별 경과시간 합계는 전체 실행시간보다 클 수 있습니다.
새 DB 테이블·PVC·IAM 확장은 이번 DAG 변경에 필요하지 않습니다. cooldown이면
`blocked_until` 이후 재개를 기다리며 반복 수동 실행으로 대기 상태를 우회하지 않습니다.
동시 처리만 되돌릴 때는 `news_collector_workers=1`로 설정합니다. 새 버전 전체를 롤백할 때는
DAG Pause → 실행 종료 확인 → 이전 DAG와 호환되는 이전 수집기 이미지·설정 함께 복원 순서입니다.
새 DAG에 이전 이미지만 등록하면 새 CLI 인자를 인식하지 못할 수 있습니다.
가상 생성기로 되돌려야 한다면 새 수집기 실행 종료를 확인한 뒤 `generate_news`를 Unpause합니다.
이 변경은 새 GCP 자원·PVC를 추가하지 않습니다. 실행 비용은 기존 GKE 작업 Pod와 OpenRouter 요청입니다.

#80 롤백 시 collector DAG를 Pause하고 진행 중 실행 종료를 확인한 뒤 이전 DAG와 수집기 이미지·
설정을 함께 복원합니다. 미완료 정리를 끄려면 news_collector_discard_previous_unfinished=false를
지정합니다. 이미 정리된 대기 행은 복원되지 않으며 최종 뉴스는 유지됩니다. 기사·시간 상한을 늘리면
네이버 요청량과 OpenRouter 비용도 늘 수 있으므로 실행 보고서의 처리량을 함께 확인합니다.


### 네이버 DAG 변경 검증

`tests/test_collect_naver_news_postgres.py`는 운영과 같은 Airflow 3.2.2,
Kubernetes provider 10.17.1, standard provider 1.13.1에서 DAG import·직렬화·최종 Pod 생성,
모델·temperature·이미지 및 동시 작업/유예 설정 전달, 잘못된 값의 실행 전 차단을 검사합니다.
래퍼 timeout의 구조화 로그·실패 전파와 실제 Python 자식의 강제 종료·회수도 검사합니다.
실제 프로세스 종료 테스트에서는 운영 상한을 0.5초로 축소하며 외부 API·GKE를 호출하지 않습니다.
기존 생성기 DAG 회귀 검증은 `tests/test_generate_news.py`로 유지합니다.
CI `.github/workflows/naver-dag-ci.yml`이 같은 핀 버전으로 두 테스트를 실행합니다.
