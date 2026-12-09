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
  단, `valid`에 impression이나 클릭이 0건이거나, `valid` impression이 3,000건 이상인데 클릭 비율이 1%보다 낮으면 정상적인 저트래픽이 아니라 수집 중단으로 보고 종료 코드 97로 실패한다(아래 「학습 전 데이터 품질 검사」).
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
| 99 | 클릭이 부족하다(valid 클릭 1건 이상이고, valid impression이 3,000건 미만이거나 클릭 비율 1% 이상) | skipped |
| 97 | 데이터 품질 실패: 설정 불일치, 수집 중단 또는 품질 기준 위반(아래) | 재시도 없이 failed, Slack 알림. champion 그대로 |
| 1 | 그 밖의 오류(BigQuery·Feast·MLflow 등) | retries(2번) 뒤 failed, Slack 알림. champion 그대로 |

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

- 알림: `train_pctr` task가 실패하면 Slack 알림이 간다(아래 「실패 알림」). 전날 대비 줄어든 비율로 알리는 일은 #73에서 한다.

### 학습 전 데이터 품질 검사 (`training/data_quality.py`)

세 단계로 본다. 모두 이유를 `데이터 품질 실패: ...` 줄로 남기고 종료 코드 97로 끝난다.

0. 설정 불일치(`config_mismatch`): `build_training_set.py`가 BigQuery 조회 전에 본다. 아래 기준값은 `train_include_simulator=true`로 잰 값이라(`BASELINE_INCLUDE_SIMULATOR = True`), Variable이 지워지거나 `false`가 되면 기준이 맞지 않는다는 이유로 바로 멈춘다(BigQuery·Feast 조회 없음, Slack 하루 1번).
   이 검사가 없으면 `false`일 때 결과가 날마다 갈린다. 운영 BigQuery로 실제 독자만 다시 재 보니 12/7·12/8·12/9 실행의 valid 클릭이 0·1·20건이라 97(「clean.actions 적재가 멈췄는지 본다」라는 틀린 이유)·99(알림 없는 skip)·99로 끝났다.
1. 수집 중단(`collection_stopped`): 클릭 부족 검사(99)보다 먼저 본다. `build_training_set.py`(Feast 조회 전)와 `train_lgbm.py`가 같은 함수를 쓴다.
   먼저 읽을 열(`READ_COLUMNS`: `split`·`label`·`reader_id`·`article_id`)이 있는지 본다. 없으면 `KeyError`(종료 코드 1, retries만큼 BigQuery·Feast 재조회) 대신 `training set에 ... 열이 없다` 이유로 97이다. `train_lgbm.py`는 parquet을 읽은 직후, `check`도 첫 줄에서 같은 함수(`missing_columns`)로 본다.
   valid 구간(최근 24시간)에 impression이 0건이면 `clean.served` 적재, 클릭이 0건이면 `clean.actions` 적재가 멈춘 것으로 본다.
   valid impression이 평소만큼(`min_valid_rows` 3,000건 이상) 있는데 클릭 비율이 `min_ctr`(1%)보다 낮으면 클릭 로그 일부가 끊긴 것으로 본다. 이 검사가 99 뒤에만 있으면 valid 클릭이 1~19건일 때 99(skip)로 알림 없이 넘어간다.
   impression도 적고 클릭이 1건이라도 있으면 정상적인 저트래픽이라 기존대로 99(skip)다. train 구간만 클릭이 0건이어도 99다(최근 로그는 들어오고 있다).
2. 품질 기준(`check`): 클릭 부족 검사(99)를 통과한 뒤, 학습 전에 아래 표 기준을 본다. 하나라도 벗어나면 `DataQualityError`로 멈춘다.

⚠️ `train_include_simulator=true`인 동안은 **실제 독자 경로(frontend → 로깅 서버)만 멈춘 경우를 잡지 못한다.** 가상 독자(`ingest/simulate_readers.py`)는 로깅 서버를 거치지 않고 GCS에 직접 쓰므로, 실제 독자 로그가 끊겨도 valid impression(약 7,000~8,700건)과 클릭 비율(3~4%대)이 거의 그대로라 세 검사를 모두 통과한다. 실제 독자 valid 클릭은 지금도 12/7·12/8·12/9 실행에서 0·1·20건뿐이다. 이 검사가 잡는 수집 중단은 두 경로가 함께 지나는 구간(GCS → `load_raw` → `clean_events` → BigQuery)이 멈추거나 가상 독자 쓰기까지 같이 멈춘 경우다.

- `dags/train_pctr.py`의 `TrainPodOperator`가 종료 코드 97을 `AirflowFailException`으로 바꾼다. 같은 데이터라 다시 돌려도 같으므로 `retries=2`가 남아도 재시도하지 않고(BigQuery·Feast 조회를 반복하지 않는다) 바로 failed가 되고 Slack 알림이 한 번 간다.
- `train_result`는 upstream_failed가 되어 DAG run이 failed로 남는다.
- `TrainPodOperator`는 `remote_pod`가 없거나 학습 컨테이너에 `terminated`가 없으면(노드 유실 등) 종료 코드를 알 수 없어 `학습 Pod 종료 코드를 읽지 못했다` 경고를 남기고 일반 실패로 retries를 따른다. provider의 `skip_on_exit_code`(98·99)도 같은 값을 읽으므로 같은 조건이다. 이 경로로 빠지면 시도 횟수가 2 이상이고 각 시도 로그에 `데이터 품질 실패:` 줄이 반복된다.
- 상류(`load_raw`·`clean_events`)가 늦기만 해서 02:30 KST 실행에 valid 구간이 비었으면 그날 run은 97로 failed가 되고 Slack 알림이 간다. 데이터가 들어온 뒤 Airflow 화면에서 `train_pctr` task를 downstream 포함으로 Clear하면 같은 logical date(같은 `TRAIN_END`)로 다시 돈다. 아무도 Clear하지 않으면 다음 날 02:30 실행이 그 데이터까지 넣어 학습한다(champion 갱신이 하루 늦어진다).
- 학습·MLflow 등록 전에 멈추므로 champion은 바뀌지 않는다. `restart_inference_server`는 champion과 서빙 버전이 같아 skip한다.
- 통과하면 측정값을 `데이터 품질: ...` 줄과 MLflow param `dq_*`로 남긴다.
- 로컬 가짜 로그 실험은 `--skip-quality-check`로 건너뛴다. 운영 DAG는 쓰지 않는다.

| 검사 | 기준 | 관측값(12/1~12/8 실행) | 이 기준이 잡는 것 |
|---|---|---|---|
| 행 수 | 5,000 이상 | 10,906 ~ 64,523 | 로그 적재·정제가 멈춤 |
| valid 행 수 | 3,000 이상 | 6,951 ~ 8,726 | 최근 하루 로그가 끊김 |
| 독자 수 | 100명 이상 | 193 ~ 219 | 제외 규칙이 독자를 너무 많이 뺌 |
| 기사 수 | 200개 이상 | 506 ~ 2,448 | 기사 수집이 멈춤 |
| 클릭 비율(train·valid 각각) | 1% ~ 20% | train 4.10 ~ 4.75%, valid 3.27 ~ 4.25% | 클릭 로그 끊김, label join 중복 |
| label 값 | 0·1만 | 0·1 | label 계산 오류 |
| `reader_id`·`article_id`·`event_timestamp`·`label`·`split`·`position`·`hour` null | 0% | 0% | `clean.served` 깨짐 |
| `a_emb`·`category`·`article_age_h` null | 5% 이하 | 0 ~ 0.05% | 기사 임베딩·메타 누락 |
| `u_emb`·`hours_since_last_click` null | 80% 이하 | 14.8 ~ 57.5% | `reader_profile` 원천 표 깨짐(100%) |

관측값을 잰 방법(12/8):

- 행·클릭·독자·기사 수는 12/1~12/8 02:30 KST 실행 8번의 학습 창을 운영 BigQuery `clean.served`·`clean.actions`·`clean.excluded_readers`로 다시 쟀다.
  학습 쿼리와 같은 조건이다(`train_include_simulator=true`, `DATA_VALID_FROM=2026-11-27T06:00Z`, `TRAIN_DAYS=14`).
  12/7 실행 값 56,969행은 #75에 적힌 운영 로그 값과 같다.
- null 비율은 그중 12/1·12/6·12/8 실행을 `training/build_training_set.py`로 실제 training set까지 만들어 쟀다(Feast 임시 표는 `dev_yoonmo`).

| 실행(KST) | 행 | valid 행 | 클릭 | 독자 | 기사 | train CTR | valid CTR | `u_emb` null | `category` null |
|---|---|---|---|---|---|---|---|---|---|
| 12/1 | 10,906 | 7,452 | 481 | 193 | 506 | 4.75% | 4.25% | 57.47% | 0% |
| 12/2 | 19,632 | 8,726 | 820 | 210 | 789 | | | | |
| 12/3 | 27,740 | 8,108 | 1,152 | 216 | 1,013 | | | | |
| 12/4 | 35,084 | 7,344 | 1,467 | 216 | 1,301 | | | | |
| 12/5 | 42,472 | 7,388 | 1,748 | 216 | 1,589 | | | | |
| 12/6 | 49,423 | 6,951 | 2,036 | 216 | 1,877 | 4.12% | 4.14% | 18.40% | 0% |
| 12/7 | 56,969 | 7,546 | 2,334 | 216 | 2,162 | | | | |
| 12/8 | 64,523 | 7,554 | 2,581 | 219 | 2,448 | 4.10% | 3.27% | 14.77% | 0.05% |

⚠️ 기준은 가상 독자를 넣는 지금 설정(`train_include_simulator=true`, 행의 92 ~ 99%가 가상 독자) 기준이다.
실제 독자만 쓰면 클릭 비율이 0.16 ~ 0.63%라 클릭 비율 하한(1%)에 걸린다. 그 설정으로 바꿀 때는 `training/data_quality.py`의 `Limits`와 `BASELINE_INCLUDE_SIMULATOR`를 같이 고친다(안 고치면 위 0단계에서 97로 멈춘다).
기준은 데이터가 쌓이면 다시 잰다(학습 창이 14일을 다 채우면 행 수가 약 10만 행에서 멈춘다).

### 실패 알림 (Slack)

`dags/train_pctr.py`의 모든 task는 최종 실패하면 `dags/slack_alert.py`의 `notify_failure`로 Slack Incoming Webhook에 알린다.
재시도 전 실패에는 보내지 않는다. 글은 고정 요약이다: dag·task·run·시도 횟수·Airflow 로그 주소.

- 예외 원문은 보내지 않는다. `KubernetesPodOperator` 예외에는 Pod 이름·설정이 들어가고, Pod 안의 실패 이유(예: `readers 80 < 최소 100`)는 들어가지 않는다.
- 실패 이유는 로그 주소를 열어 본다. 데이터 품질 실패는 `데이터 품질 실패:` 줄에 있다.
- 학습 Pod는 `log_pod_spec_on_failure=False`라 실패 예외·로그에 V1Pod 전체를 남기지 않는다.

- 주소는 Airflow Variable `slack_webhook_url`에서 읽는다. 없거나 비어 있으면 알림 없이 넘어간다.
- `apache-airflow-providers-slack`을 쓰지 않고 표준 라이브러리 `urllib`로 보낸다. 보내기가 실패해도 task 상태는 바뀌지 않는다.
- 다른 DAG에 붙일 때는 `import slack_alert` 뒤 `default_args`에 `"on_failure_callback": slack_alert.notify_failure`를 넣는다.

재시작 task는 Airflow 스케줄러 안에서 돈다(LocalExecutor). 스케줄러 계정의 `inference` 네임스페이스 deployment `get`·`patch` 권한이 필요하다.
추론 서버는 `MODEL_URI=models:/pctr@champion`으로 떠 있어야 한다.
