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

## 하이퍼파라미터 탐색 (Optuna, `training/hpo.py`)

기본 파라미터로 한 번 학습한 뒤, Optuna TPE(베이즈 최적화)로 LightGBM 파라미터를 찾고 그 파라미터로 다시 학습한다. 등록·champion 비교는 다시 학습한 모델로 한다.

- 탐색은 train 안에서만 한다. 학습은 `fit`, 점수는 `calib` AUC(train의 최근 10%)다. `valid`는 탐색에 넘기지 않는다. `valid`에 맞춰 고르면 champion 비교 AUC가 실제보다 좋게 나온다.
- 탐색 공간: `num_leaves` 15~255, `learning_rate` 0.01~0.2, `min_data_in_leaf`(= min_child_samples) 10~200, `feature_fraction` 0.1~0.8, `bagging_fraction` 0.5~1.0, `lambda_l1`·`lambda_l2` 1e-8~10. 0번 trial은 기본 파라미터다. MedianPruner는 완료 trial이 5개가 되기 전에는 끊지 않으므로 0번 trial은 pruning되지 않는다.
- `--hpo-trials`(환경 변수 `HPO_TRIALS`, 기본 20)와 `--hpo-timeout`(`HPO_TIMEOUT_S`, 기본 600초) 중 먼저 닿는 쪽에서 멈춘다. Airflow Variable은 `train_hpo_trials`·`train_hpo_timeout_s`다.
- **탐색을 끄려면 `HPO_TRIALS=0`(`--hpo-trials 0`)을 쓴다.** `HPO_TIMEOUT_S=0`은 끄는 설정이 아니다. HPO를 켠 상태에서 `HPO_TIMEOUT_S`가 0·음수·`inf`·`nan`이면 학습을 시작하기 전에 argparse 에러(종료 코드 2)로 멈춘다.
- trial 안에서 예외가 나도 학습은 멈추지 않는다(`study.optimize(catch=(Exception,))`). 예외가 난 trial은 `FAIL`로 남고 Optuna WARNING 로그에 파라미터와 예외가 찍히며, metric `hpo_failed`로 센다. 다른 trial은 계속 돈다. Optuna 기본값 `catch=()`면 trial 하나의 예외가 `train_lgbm.py`를 종료 코드 1로 끝내 이미 학습한 기본 모델도 저장·등록되지 않는다. 메모리 초과로 커널이 Pod를 죽이는 경우(OOMKill, 종료 코드 137)는 Python 예외가 아니라 막지 못한다.
- 끝난 trial이 하나도 없으면(예: 첫 trial 전에 제한 시간이 지남, 모든 trial이 예외로 실패) 예외 없이 기본 파라미터 모델을 저장·등록한다. 이때 metric `hpo_complete`는 0이다.
- `lgb.Dataset`은 탐색과 기본 학습·재학습 모두 `feature_pre_filter=False`로 만든다(`hpo.DATASET_PARAMS`). 그래서 재학습 모델은 best trial의 calib AUC를 그대로 낸다(12/8 `ts_1207`: 0.808524 = 0.808524. 이 설정 전에는 기본값 True로 다시 만들어 0.801802였다). 기본 모델은 0번 trial과 `lambda_l1`(0 대 1e-8)만 달라 calib AUC가 거의 같다(0.807294 대 0.807327).
- optuna가 없는 학습 이미지(교체 전)에서는 HPO만 건너뛰고 기본 파라미터로 학습한다. 로그에 "HPO 건너뜀"이 남는다.
- 가망 없는 trial은 10 round마다 calib AUC를 보고 MedianPruner가 끊는다.
- 메모리: 행렬을 새로 만들지 않는다(이미 만든 fit·calib을 쓴다). leaf histogram 캐시는 `histogram_pool_size=256`MB로 묶는다. 묶지 않으면 `num_leaves` 255 trial에서 약 400MB가 더 든다.
- MLflow: 찾은 파라미터는 param으로, `default_valid_auc`(기본 파라미터 모델), `hpo_best_calib_auc`, `hpo_default_calib_auc`, `hpo_trials`·`hpo_complete`·`hpo_pruned`·`hpo_failed`·`hpo_seconds`는 metric으로 남긴다.

```bash
HPO_TRIALS=20 HPO_TIMEOUT_S=600 uv run --frozen --extra train python training/train_lgbm.py \
  --training-set features/feast/data/training_set.parquet
uv run --frozen --extra train python training/train_lgbm.py --hpo-trials 0   # 끄기
```

12/8 로컬 비교(운영 BigQuery 읽기 + Feast로 `build_training_set.py`와 같은 방식으로 만든 training set, `OMP_NUM_THREADS=2`, `HPO_TRIALS=20`, `HPO_TIMEOUT_S=600`, Dataset `feature_pre_filter=False`):

| training set | 행(fit 클릭) | valid AUC 기본 → HPO | trials(완료/pruned) | HPO 구간 `hpo_seconds` | 전체 시간 기본 → HPO | 최대 메모리 기본 → HPO |
|---|---|---|---|---|---|---|
| 12/8 02:30 운영 실행(v7, 12/7까지 데이터)과 같은 조건 | 64,523 (2,101) | 0.7621 → **0.7654** | 20 (9/11) | 414초 | 83초 → 531초 | 2.05GB → 1.93GB |
| 12/6 02:30 실행 시각(12/5까지 데이터), 같은 조건 | 49,423 (1,592) | 0.7600 → **0.7657** | 20 (12/8) | 513초 | 46초 → 601초 | 1.73GB → 1.69GB |
| 12/8 실행 시각, `DATA_VALID_FROM` 없이 14일 전체 | 192,485 (6,655) | 0.7422 → **0.7512** | 7 (6/1), 600초 제한에 닿음 | 838초 | 148초 → 1,556초 | 4.79GB → 4.79GB |

- 기본 행의 valid AUC 0.7621은 12/8 02:30 운영 로그(pctr v7)와 같다. 메모리는 `/usr/bin/time`의 max RSS다.
- 시간은 `/usr/bin/time`의 wall이다. 이번 측정은 다른 작업과 CPU를 나눠 쓴 상태라 길게 나왔다(같은 `ts_1207` 기본 학습을 한가할 때 다시 재면 22초). 시간은 비교용으로만 본다.
- 메모리는 HPO보다 training set 크기에 달려 있다. 192,485행은 HPO 없이도 4.79GB라 limit 5Gi에 가깝다(#75).
- Optuna는 trial 사이에서만 제한 시간을 본다. 그래서 마지막 trial만큼 `HPO_TIMEOUT_S`를 넘을 수 있다. 14일 전체 행은 HPO 구간(`hpo_seconds`)이 838초로 600초를 238초 넘었다. 전체 시간은 여기에 기본 학습·재학습이 더해진다.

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
