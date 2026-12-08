# baseline LightGBM 학습

Feast training set(`features/feast/data/training_set.parquet`)으로 PCTR baseline LightGBM을 학습한다.

입력은 일반 9열 + `u_emb` 768 + `a_emb` 768 + `label` + `split`이다. `label`은 impression 기준 클릭 여부다.

## 실행

```bash
uv sync --frozen --extra train
uv run --frozen --extra train python training/train_lgbm.py \
  --training-set features/feast/data/training_set.parquet \
  --model-out models/lgbm.txt
```

- `models/`는 gitignore라 모델 파일은 커밋하지 않는다.
- `--rounds`, `--early-stopping`, `--learning-rate`, `--num-leaves`, `--feature-fraction`으로 조정한다.
- `fit`(train의 앞 90%)은 negative를 클릭과 1:1로 줄여 학습한다. `calib`(train의 최근 10%)과 `valid`는 줄이지 않는다.
- sampling 때문에 커진 확률은 `calib`으로 보정한다(Platt scaling). 보정값은 모델의 leaf 값에 넣어서 `predict()`가 보정된 pctr을 낸다.
- early stopping도 `calib`으로 하고, 최종 점수는 `valid`로만 잰다.
- `fit`·`calib`·`valid` 중 하나라도 클릭이 20건(`--min-clicks`)보다 적으면 학습하지 않고 종료 코드 99로 끝난다.
- cold `u_emb`는 NaN으로 두고 LightGBM의 결측 처리에 맡긴다.

## MLflow (선택)

`MLFLOW_TRACKING_URI`가 있으면 실험 기록과 모델 등록을 한다. `MODEL_NAME` 기본값은 `pctr`이고, 등록 뒤 같은 `valid`로 잰 AUC가 이전 champion보다 높을 때만 `champion` alias를 옮긴다. champion이 7일(`--champion-max-age-days`, 임시값)보다 오래되면 AUC 하락이 0.02(`--max-auc-drop`) 안일 때만 옮긴다. 새 모델 AUC가 0.55(`--min-auc`)보다 낮으면 첫 모델이어도 옮기지 않는다(상류 피처가 깨진 모델 차단).

training set에 `simulated` 열이 없으면 등록만 하고 champion은 옮기지 않는다. `simulated` 열은 `training/build_training_set.py`가 실제 로그로 만들 때만 붙인다. 그래서 아래 예시처럼 `--training-set` 없이 로컬 가짜 로그로 학습한 모델은 champion이 되지 않는다.

champion과 피처 열(이름·순서)이 다르면 새 모델을 등록만 하고 champion은 옮기지 않는다. 지금 떠 있는 추론 서버 이미지가 새 열을 읽지 못할 수 있기 때문이다. 피처를 바꿀 때는 학습 이미지 → 새 모델 등록 → 새 추론 서버 이미지 배포 → MLflow에서 그 버전에 champion alias를 직접 옮김 순서로 한다. 다음 `train_pctr` 실행의 `restart_inference_server`가 바뀐 champion을 보고 추론 서버를 재시작한다. 추론 서버는 시작할 때 모델 피처 열이 `serving/matrix.py`와 다르면 뜨지 않는다.

입력 행렬(열 순서·결측 채우기)은 `serving/matrix.py` 하나를 추론 서버와 같이 쓴다. 학습 이미지는 저장소 전체를 `/app`에 두므로 `serving/matrix.py`도 들어 있다.

```bash
MLFLOW_TRACKING_URI=http://mlflow.mlflow.svc.cluster.local:5000 \
  MODEL_NAME=pctr \
  uv run --frozen --extra train python training/train_lgbm.py
```

MLflow 서버는 클러스터 안에서만 접근된다. 로컬에서는 `MLFLOW_TRACKING_URI`를 비워 두면 모델 파일만 저장한다.

## 모델 신선도 벤치마크 (`training/freshness.py`)

등록된 `pctr` 버전을 만들어진 뒤 날짜의 로그로 다시 평가해 "만들어진 뒤 경과일별 AUC" 표를 낸다. `--champion-max-age-days`(임시값 7일)를 정할 근거로 쓴다.

- 평가 데이터는 `build_training_set.py`와 같은 쿼리(label, 시험·수집기 독자 제외)와 같은 Feast join으로 만든다. `--include-simulator`는 학습(`train_include_simulator`)과 같게 둔다.
- 경과일 = (served_at − 버전 `creation_timestamp`)을 24시간 단위로 내림한 값이다. `train_lgbm.py`가 champion 나이를 재는 방법과 같다.
- `delta_auc`: 같은 행을 그때 가장 최근 버전(fresh)으로 점수 매긴 AUC 대비 차이. `self_drift`: 같은 버전의 경과일 0 AUC 대비 차이.
- fresh 후보는 `--versions`와 상관없이 등록된 전체 버전 중 학습 valid AUC가 `--min-auc`(0.55) 이상인 버전이다(`train_lgbm.py`가 champion으로 고를 수 있는 버전). `--versions`는 표에 낼 버전만 정한다.
- `auc_se`(Hanley–McNeil 표준오차)로 날마다 흔들리는 폭이 우연인지 가늠한다.

로컬에서 돌리는 법(읽기 전용. Feast BigQuery 임시 표만 `dev_yoonmo`에 생긴다):

```bash
# MLflow 서버는 localhost:5000만 Host로 허용한다(MLFLOW_SERVER_ALLOWED_HOSTS). 그래서 로컬 5000으로 연다.
ssh -L 5000:localhost:15001 bastion 'kubectl port-forward -n mlflow svc/mlflow 15001:5000'

GCP_PROJECT_ID=final-project-513508 \
  FEAST_REGISTRY_PATH=gs://final-project-513508-model-artifacts/feast/registry.pb \
  FEAST_BQ_TEMP_DATASET=dev_yoonmo VALKEY_HOST=localhost \
  MLFLOW_TRACKING_URI=http://localhost:5000 \
  uv run --frozen --extra train python training/freshness.py \
    --versions 2-7 --include-simulator true \
    --start 2026-12-01T02:30:00+09:00 --end 2026-12-08T15:00:00+09:00 \
    --eval-set models/freshness/eval.parquet --out-dir models/freshness
```

- `--eval-set` 파일이 있으면 BigQuery·Feast를 다시 부르지 않는다. 생성 조건(`--start`·`--end`·`--label-wait-hours`·`--include-simulator`·`CLEAN_BQ_DATASET`)을 parquet schema metadata에 함께 넣어 한 파일로 쓰고(임시 파일 → `os.replace`), 다시 쓸 때 하나라도 다르거나 조건이 없으면 멈춘다. `--eval-set`을 쓰면 `--start`·`--end`가 필요하다. 조건을 바꿀 때는 `--rebuild-eval-set`으로 다시 만든다.
- 예전 방식 캐시(옆 `<파일>.meta.json`)는 그대로 읽지 않는다. `--migrate-eval-meta`를 한 번 붙이면 행 수·served 범위·가상 독자 행이 메타와 맞을 때만 조건을 parquet 안으로 옮기고 `.meta.json`을 지운다.
- fresh 후보 중 평가 구간에서 fresh가 될 수 없는 버전(구간 시작 전 최신 1개보다 오래됐거나 구간 끝 뒤에 만들어진 버전)은 내려받지 않는다.
- `--real-only`는 가상 독자 행을 뺀다.
- 결과는 `<out-dir>/freshness.csv`(버전·경과일별 한 행)와 `freshness.md`(표)다. 요약에서는 학습 valid AUC가 `--min-auc`(0.55) 미만인 버전을 뺀다.

## 매일 자동 학습 (`dags/train_pctr.py`)

매일 02:30 KST에 돈다. 사람이 하는 단계는 없다.

1. `training/build_training_set.py`: `clean.served`·`clean.actions`로 label을 만들고 Feast offline에서 served 시점 피처를 붙인다.
   최근 14일, 마지막 24시간은 valid, 끝 3시간은 클릭이 도착하지 않았을 수 있어 뺀다(모두 임시값).
2. `training/train_lgbm.py`: 학습하고 MLflow에 등록한다. champion과 비교한다.
3. champion이 바뀌었으면 추론 서버를 롤링 재시작하고 새 Pod가 준비될 때까지 기다린다.

| 종료 코드 | 뜻 | Airflow |
|---|---|---|
| 0 | champion을 바꿨다 | 추론 서버 재시작 |
| 98 | 새 모델이 더 낫지 않다 | skipped |
| 99 | 클릭이 부족하다 | skipped |

가상 독자 로그(`model_version='simulator'`)는 기본으로 뺀다. `train_include_simulator=true`일 때만 넣고, 넣은 행 수를 MLflow `simulated_rows`에 남긴다.

시험 독자는 `train_include_simulator`와 상관없이 독자 단위로 뺀다(#67). 그 독자의 클릭·노출·미클릭 행이 모두 빠지고, Feast 피처에는 남는다.

| 무엇 | 어떻게 알아보나 | 넣는 곳 |
|---|---|---|
| 표시 없이 들어온 시험 독자(12/1 관심사 독자 100명, 12/1 부하 시험 독자) | `clean.excluded_readers`의 `reader_id` | `training/excluded_readers.py` |
| 관심사 독자 수집기(frontend #75) | `clean.actions.source='simulator'`인데 served `model_version`이 `simulator`가 아닌 독자 | 로깅 서버가 표시 |

`clean.excluded_readers`에 독자를 넣는 법(목록 파일은 레포에 넣지 않는다):

```bash
GCP_PROJECT_ID=final-project-513508 python training/excluded_readers.py \
  --reason "12/1 부하 시험(infra #91)" k6-...-exclusions-v2.json
```

같은 독자는 다시 넣지 않는다. 표가 없으면 만든다. 학습 쿼리는 이 표를 읽으므로, 처음 배포 전에 한 번 만들어 둬야 한다.

⚠️ 수집기 독자는 **수집을 시작하기 전에** 이 표에 등록한다. 수집기 조건(`source='simulator'` action)은 action이 한 번도 없는 독자(노출만 받고 action 전송 실패)를 잡지 못한다. 그런 독자의 노출은 label=0으로 학습에 들어간다. 목록 파일의 `reader_ids`가 비어 있으면(실패한 시험) 아무것도 쓰지 않고 끝난다.

수집기·부하 시험을 돌리는 순서:

1. 시험에 쓸 독자 ID 목록을 만든다(수집기 audit·제외 파일).
2. `training/excluded_readers.py`로 `clean.excluded_readers`에 등록하고, 등록된 수를 표에서 확인한다.
3. 수집·시험을 시작한다.
4. 시험 중에 새로 생긴 독자(진단용 feed 요청 등)가 있으면 끝난 뒤 같은 방법으로 추가한다.

### 배포·롤백 (`clean.excluded_readers`)

| 상황 | 02:30 `train_pctr` 결과 | champion·추론 서버 |
|---|---|---|
| 새 `train_work_image`인데 표가 없다 | BigQuery `Not found: Table ...excluded_readers` → 종료 코드 1, retries 뒤 failed, DAG run failed | 그대로(새 모델 없음, `restart_inference_server`는 skip) |
| 표는 있는데 비어 있다 | 정상 학습. 수집기 독자 조건만 적용된다 | 지표 기준을 넘으면 바뀐다 |
| 이미지를 이전 버전으로 되돌린다 | 정상 학습. 예전 쿼리는 표를 읽지 않아 시험 독자가 다시 들어간다 | 지표 기준을 넘으면 바뀐다 |

- 배포 순서: 표 생성·독자 등록 → PR 머지 → Airflow Variable `train_work_image` 교체.
- 롤백: Variable `train_work_image`만 이전 값으로 되돌린다. 표는 지우지 않는다(예전 이미지는 표를 읽지 않으므로 남아 있어도 영향이 없고, 다시 배포할 때 그대로 쓴다).
- dev 시험(`CLEAN_BQ_DATASET=dev_<이름>`)도 그 dataset에 `excluded_readers`가 있어야 한다. 비어 있어도 된다.

### 제외가 너무 많이 빠질 때 알아채기

`source='simulator'`가 실제 독자에게 잘못 붙으면 그 독자 행이 통째로 빠진다. `train_pctr` 로그의 `impression N행, 클릭 M`으로 본다.

- 기준: 전날 실행보다 impression 행이 **30% 넘게 줄면** 원인을 확인한다. 이 숫자는 새 이미지의 첫 운영 실행 값을 보고 다시 정한다.
- 확인 쿼리: 날짜별 `source='simulator'` 독자 수가 갑자기 늘었는지 본다.

```sql
SELECT event_date, source, COUNT(DISTINCT reader_id) AS readers
FROM `final-project-513508.clean.actions`
WHERE event_date >= DATE_SUB(CURRENT_DATE('Asia/Seoul'), INTERVAL 14 DAY)
GROUP BY 1, 2 ORDER BY 1, 2
```

- 알림: 지금 DML DAG에는 Slack 알림이 없다. 그래서 위 숫자를 학습 로그에 따로 남기고 줄어든 비율로 알리는 일은 #73에서 한다.

재시작 task는 Airflow 스케줄러 안에서 돈다(LocalExecutor). 스케줄러 계정의 `inference` 네임스페이스 deployment `get`·`patch` 권한이 필요하다.
추론 서버는 `MODEL_URI=models:/pctr@champion`으로 떠 있어야 한다.
