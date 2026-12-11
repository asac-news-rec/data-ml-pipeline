# AI 코딩 에이전트 작업 지침

> Version: 0.1.2 | Last Updated: 2026-11-10

이 문서는 Claude Code 등 AI 코딩 에이전트가 이 저장소에서 작업할 때의 기본
진입점입니다. 이 저장소는 아직 코드가 없어 **경량 구성**입니다. 상세 가이드
폴더(`.claude/docs/`)는 두지 않고, 필요한 규칙을 이 문서에 모읍니다. 사람용
협업 규칙은 `CONTRIBUTING.md`에 있습니다.

## 표기 규칙

이 저장소는 아직 구축 중입니다. 문서가 실제 상태와 어긋나지 않도록 각 내용에
상태를 표기합니다:

- **[현재]** 지금 저장소에 실제로 있는 것
- **[계획]** 만들 예정인 것. 경로·이름은 바뀔 수 있습니다
- **[미정]** 아직 팀이나 멘토가 정하지 않은 것

**[계획]·[미정] 항목을 이미 있는 것처럼 다루지 않습니다.** 존재하지 않는
파일이나 폴더를 찾거나, 문서에 적혀 있다는 이유로 임의로 만들지 않습니다.

## 언어 원칙

에이전트 응답, PR 코멘트, 리뷰 요약, 구현 노트는 한국어 격식체를 사용합니다.
사용자가 명시적으로 요청하는 경우에만 다른 언어를 사용합니다.

## 규칙 우선순위

규칙이 충돌하면 다음 순서로 적용합니다:

1. 사용자의 명시적 요청
2. `AGENTS.md`
3. `README.md`, `CONTRIBUTING.md`, 기타 저장소 문서

같은 수준이면 더 구체적이고 더 최근에 갱신된 규칙을 우선합니다.

## 프로젝트 맥락

- **프로젝트:** ASAC 파이널 프로젝트(뉴스 추천 시스템). 뉴스 서비스를 만들고,
  사용자 행동 로그를 모아, 클릭 확률(CTR)을 예측하는 모델을 학습·서빙하는
  전체 데이터 흐름을 한 바퀴 돌리는 것이 목표입니다. 모델 성능보다 **전체
  데이터 흐름과 ML 워크플로를 설명할 수 있는 것**이 중요합니다.
- **이 저장소(`asac-news-rec/data-ml-pipeline`):** 행동 로그를 정제·집계해
  피처로 만들고, 그 피처로 추천 모델을 학습·평가하는 코드를 관리합니다.
- **[현재]** README, 에이전트 하네스(`AGENTS.md`),
  협업 규칙(`CONTRIBUTING.md`), `.github/`의 이슈·PR 양식과 workflow 3개
  (`branch-name-policy.yml`, `claude.yml`, `feast-apply.yml`), `.gitignore`,
  저장소 루트 `pyproject.toml`·`uv.lock`, Airflow DAG 12개
  (`dags/hello_airflow.py`(#12), `dags/export_behavior_logs.py`(#14),
  `dags/materialize_feast.py`(#16), `dags/load_raw.py`(#32), `dags/clean_events.py`(#34),
  `dags/embed_articles.py`(#36), `dags/build_feast_sources.py`(#38), `dags/generate_news.py`,
  `dags/simulate_readers.py`(#44), `dags/train_pctr.py`(#52), `dags/build_news_rakings_airflow.py`,
  `dags/collect_interest_readers.py`(#67, 임시 관심사 수집)),
  학습 `training/`(training set·LightGBM·MLflow),
  추론 서버 `serving/`(`/v1/rank`·`/v1/recommend`), GCS → BigQuery raw 적재
  `ingest/load_raw.py`, raw → clean 정제 `transform/clean_events.py`, 기사 임베딩
  `ingest/embed_articles.py`, Feast 원천 표 `transform/build_feast_sources.py`, 테스트 `tests/test_load_raw.py`·
  `tests/test_clean_events.py`·`tests/test_embed_articles.py`·`tests/test_build_feast_sources.py`, 행동 로그 내보내기 구간 테스트
  `tests/test_export_bounds.py`, 수집 DAG 계약 테스트 `tests/test_interest_collector.py`,
  수집 Pod 템플릿 `dags/pod_templates/interest-collector.yaml`, 운영 문서 `docs/interest-collector.md`,
  Feast 피처 스토어 `features/feast/`(로컬 parquet +
  SQLite, BigQuery 오프라인, GCS registry + Valkey 온라인)가 있습니다. 행동 로그
  내보내기·raw 적재·clean 정제 DAG의 운영 Airflow 3.2.2 실검증은 아직 완료하지 않았고, 뉴스 순위 집계
  DAG `dags/build_news_rakings_airflow.py`와 Pod 템플릿이 있으며, 실제 집계 코드·이미지·DB 테스트는
  `backend/ranking/`에서 관리합니다. 뉴스 순위 집계의
  운영 테이블·권한과 배포 상태는 운영 환경에서 별도로 확인해야 합니다.
- **[임시]** 한 바퀴 시험용 `dags/simulate_readers.py`(#44)가 가상 독자 행동 로그를
  로깅 서버 내보내기 형식으로 GCS에 직접 씁니다. 실제 독자 로그가 생기면 지웁니다.
- **[계획]** 아래 구조로 만들 예정입니다. 경로·이름은 바뀔 수 있습니다.

```
dags/          # Airflow DAG (매시: 적재·정제·집계·피처, 매일: 집계·재학습)
features/      # 피처 계산 SQL과 서빙용 내보내기(Valkey)
training/      # 학습 데이터 구성, 모델 학습·평가 (baseline, LightGBM) [현재]
serving/       # 추론 서버 점수화 코드 [현재]
docs/          # [현재] 관심사 독자 수집 운영 문서
```

- **[현재]** Python 패키지 관리는 `uv`로 정했습니다. 의존성은 저장소 루트
  `pyproject.toml`에 묶음(`airflow-dag`, `embed`, `train`, `serving`)으로 두고 `uv.lock`으로 버전을
  고정합니다. **[미정]** lint·테스트 도구, 이벤트
  필드 이름 일부.
- 설계 배경은 `blueprint` 저장소의 처리·피처·모델 페이지(`yunmo.html`)를
  참조합니다.
- 저장소는 5개입니다:

| 저장소 | 내용 |
| --- | --- |
| `infra` | 로컬 개발 환경(Docker Compose), 클라우드 인프라 |
| `backend` | 뉴스 백엔드 서버 |
| `frontend` | 화면과 행동 이벤트 수집 |
| `data-ml-pipeline` | 이 저장소. Airflow DAG, 피처, 학습 |
| `blueprint` | 전체 청사진(설계 문서) |

**저장소 경계 (자주 틀리는 곳):**

- Airflow 자체(컨테이너, 설정, 실행 환경)와 클라우드 리소스(BigQuery 데이터셋,
  GCS 버킷, MLflow·Valkey 서버, IAM)는 `infra` 소유입니다. 이 저장소는 그 위에서
  도는 DAG와 코드만 둡니다. **[계획]** infra의 compose가 옆에 클론한
  `../data-ml-pipeline/dags`를 Airflow에 마운트합니다.
- 행동 이벤트의 형식(필드 이름, 이벤트 종류)은 `frontend`·`backend`와 합의한
  계약입니다. 이 저장소에서 임의로 바꾸지 않습니다.
- 서비스 코드(뉴스 서버, 화면, 로깅 서버)는 이 저장소 범위가 아닙니다.

## 핵심 규칙

- 코드가 변경되는 작업은 반드시 이슈를 먼저 발행하고, 그 이슈의
  `Create a branch`로 브랜치를 생성합니다. 브랜치 이름은
  `<type>/<이슈번호>-<영어-소문자-하이픈>`이며, 이슈번호는 실제 이슈 번호와
  같아야 합니다. 상세는 `CONTRIBUTING.md`를 따릅니다.
- 새 추상화보다 기존 저장소 패턴을 우선합니다. 아직 패턴이 없는 영역은 위
  계획 구조를 따릅니다.
- 구조 변경과 동작 변경은 분리합니다.
- 요청된 변경에 필요하지 않은 광범위한 리팩터링은 피합니다.
- 학습 데이터는 노출 시각 이전에 알 수 있던 값만 씁니다(시점 기준 조인).
  미래 정보가 피처에 섞이면 오프라인 지표가 실제보다 좋게 나옵니다.
- BigQuery 쿼리는 파티션 필터를 쓰고 `SELECT *`를 피합니다. 비용은 저장보다
  쿼리가 읽는 바이트에서 나옵니다.
- 테이블·피처 스키마나 이벤트 필드 같은 데이터 계약을 바꾸면 같은 PR에서
  관련 문서를 갱신하고, 영향받는 팀원을 리뷰어로 넣습니다.
- 관련 문서가 다른 저장소(예: `blueprint`)에 있으면 그 저장소에 별도 PR을 올리고,
  두 PR 본문에 서로 링크를 겁니다.
- 커밋 메시지, PR 본문, 이슈 본문은 작성 전에 `.github/`의 양식과
  `CONTRIBUTING.md`의 컨벤션을 읽고 그 구조를 그대로 따릅니다.
- 동작, 명령어, 설정이 바뀌면 관련 `.md` 문서 갱신을 같은 PR에 포함합니다.
- 문서에 구체적 예시(필드명, 타입, 스키마, SQL)를 적을 때는 해당 정본(스키마
  정의, 피처 정의서)을 열어 대조한 뒤 커밋합니다.
- 학습용 환경이라도 실제 회사 운영 기준으로 작업합니다: 이슈→브랜치→
  Draft PR→리뷰→squash merge 워크플로우를 생략하지 않습니다.

## 금지 사항

- `main`에 직접 push하지 않습니다. 모든 변경은 PR을 거칩니다.
- 사용자 확인 없이 GitHub 원격에 영향을 주는 작업(issue/PR 생성·수정·close,
  label, 원격 branch push·삭제, Secrets·Ruleset 변경)을 하지 않습니다.
- `.env`, service account key, API 키(LLM 키 포함) 같은 secret 값을 커밋하거나
  코드·로그·PR 본문에 적지 않습니다. 공유가 필요하면 값이 비어 있는
  `.env.example`만 커밋합니다.
- 생성된 데이터·모델 파일(`*.csv`, `*.parquet`, `*.pkl`, 모델 바이너리,
  `mlruns/`)을 커밋하지 않습니다.
- 사용자가 요청하지 않은 BigQuery 테이블 삭제·덮어쓰기, GCS 객체 삭제를 하지
  않습니다. 시험은 개인별 dataset에서 합니다 **[계획]**.
- 컨벤션 외 커밋 type을 쓰지 않습니다. 허용: `feat`, `fix`, `exp`, `docs`,
  `refactor`, `chore`.
- 이미 push된 브랜치를 사용자 동의 없이 force push하지 않습니다.

## Python 작성 규칙

lint·테스트 도구는 아직 정하지 않았습니다([미정]). 도구가 정해지면 실행 명령을
여기에 추가합니다. 아래 규칙은 지금 있는 Python 코드에 적용합니다.

- 함수에는 반환 타입을 포함한 타입 힌트를 답니다.
- 모듈 최상단 docstring에 이 모듈이 파이프라인의 어느 구간(적재 → 정제 →
  집계 → 피처 → 학습 데이터 → 학습·평가 → 서빙 내보내기)을 맡는지 적습니다.
- 설정 값(버킷, dataset 이름, 날짜)은 환경 변수나 인자로 받고 하드코딩하지
  않습니다.
- 에러는 삼키지 않습니다. 실패한 작업과 안전한 맥락(테이블, 파티션)을
  메시지에 담고, 시크릿은 담지 않습니다.
- 테스트는 외부 서비스(BigQuery, GCS, MLflow)를 mock으로 격리합니다.

## 로컬 개발

- Python 패키지는 `uv`로 관리합니다. 저장소 루트에서 `uv sync --frozen --extra
  airflow-dag`(materialize 작업 이미지와 같은 의존성) 또는 `--extra train`으로
  설치합니다.
- lint·테스트 도구와 실행 명령은 아직 없습니다([미정]).
- DAG는 infra 레포의 compose로 띄운 로컬 Airflow에서 확인합니다. 두 레포를
  같은 폴더 아래 나란히 클론합니다 (`infra/`, `data-ml-pipeline/`).
- 실값 환경 변수는 `.env`에 두고 커밋하지 않습니다.
- BigQuery는 로컬에서도 실제 GCP에 붙습니다. 인증은
  `gcloud auth application-default login`(ADC)을 씁니다.

## 계획 먼저

비자명한 변경(새 DAG, 테이블·피처 스키마 변경, 학습 데이터 구성 변경, 대규모
다중 파일 수정, workflow 권한 변경)은 구현 전에 계획을 작성합니다.

- 계획은 이슈 본문이나 PR 설명에 적고, 길면 `docs/` 아래 문서로 남깁니다.
- 계획에는 목적, 변경 범위, 데이터 계약 영향, 검증 방법을 적습니다.

문서만 수정하거나 범위가 좁은 변경은 스레드 내 짧은 계획으로 진행할 수
있습니다.

## 검증

현재 항상 실행하는 검증:

```bash
git diff --check
```

변경 영역별 검증:

- GitHub workflow 변경: 로컬에 `actionlint`가 있으면 함께 사용합니다.
- Python 변경: Airflow가 설치된 환경에서 `python -m unittest discover -s tests -v`를 돌립니다. lint 도구는 아직 없습니다([미정]).
- DAG 변경: 로컬 Airflow에서 DAG가 import 오류 없이 로드되는지 확인합니다.
- SQL 변경 **[계획]**: BigQuery dry run으로 문법과 읽는 바이트를 확인합니다.

## 리뷰 기준

PR 리뷰 시 심각도 순으로 구체적 발견 사항을 먼저 제시합니다. 중점 사항:

- 정확성 버그와 기존 동작의 의도치 않은 변경
- 시크릿·자격 증명 처리 위험
- 데이터 계약(테이블·피처 스키마, 이벤트 필드) 변경 위험
- 학습 데이터의 미래 정보 누수 (시점 기준 조인 위반)
- BigQuery 비용 (파티션 필터 누락, `SELECT *`)
- 변경된 동작에 대한 테스트 누락·부실
- 새 폴더·DAG·필수 환경 변수를 도입하면서 이 문서와 `README.md`를 갱신하지
  않은 문서 드리프트

구체적 코드 이슈는 인라인 코멘트로, 요약 코멘트는 짧게 유지합니다.
