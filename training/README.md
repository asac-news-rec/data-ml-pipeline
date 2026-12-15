# PCTR 학습 (LightGBM · XGBoost)

Feast training set(`features/feast/data/training_set.parquet`)으로 PCTR 모델을 학습한다.

| 스크립트 | 모델 | MLflow 등록 이름 | A/B arm(`serving/ab.yaml`) |
|---|---|---|---|
| `training/train_lgbm.py` | LightGBM (baseline) | `pctr` | control |
| `training/train_xgb.py` | XGBoost | `pctr_xgb` | treatment |

두 스크립트는 모델만 다르다. 같은 training set, 같은 피처 열(`serving/matrix.py`), 같은 fit/calib/valid 분할·negative sampling(`train_xgb.py`가 `train_lgbm.py` 함수를 그대로 쓴다), 같은 Platt 보정, 같은 champion 교체 규칙(`should_promote`)이다. 아래 설명은 LightGBM 기준이고 XGBoost도 같다(차이는 「XGBoost」 절).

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
- 이 나누기와 줄이기는 `build_training_set.py`가 Feast 피처를 붙이기 **전에** 한다(#114). 버릴 negative에 피처 1,545열을 붙이지 않아 학습 Pod 메모리가 줄어든다. 결과 parquet의 `part` 열(`fit`/`calib`/`valid`)을 `train_lgbm.py`·`train_xgb.py`가 그대로 쓰고, `--calib-fraction`은 `part` 열이 없는 training set에만 쓴다. 나누는 비율과 seed는 `TRAIN_CALIB_FRACTION`(0.1)·`TRAIN_SEED`(42) 환경변수다.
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

## XGBoost (`train_xgb.py`, A/B treatment)

```bash
uv run --frozen --extra train python training/train_xgb.py \
  --training-set features/feast/data/training_set.parquet \
  --model-out models/xgb.json
```

- `train_lgbm.py`와 같은 함수로 데이터를 나누고 뽑는다(`split_calibration`, `sample_negatives`, 같은 `--seed`면 같은 행).
- 기본 파라미터: `max_depth` 4, `eta` 0.05, `colsample_bytree` 0.3(LightGBM `feature_fraction`과 같다), `subsample` 0.8, `lambda` 1, `tree_method` hist, 최대 500 round, `calib` AUC로 early stopping 50. 탐색(HPO)은 하지 않는다.
- 보정: `calib`에서 margin으로 Platt scaling을 맞추고, leaf 값에 `a`를 곱하고 `base_score`를 바꿔 모델에 넣는다. 그래서 `predict()`(추론 서버는 `inplace_predict`)가 보정된 pctr을 낸다. 바꾼 모델 예측이 공식과 1e-4 넘게 다르면 멈춘다(XGBoost 모델 형식이 바뀐 경우).
- MLflow 등록 이름은 `pctr_xgb`(`MODEL_NAME`으로 바꾼다), `mlflow.xgboost`, JSON 형식. champion 교체 규칙은 LightGBM과 같고 비교 대상은 `pctr_xgb`의 이전 champion이다. run tag `model_type=xgboost`.
- 패키지는 `xgboost-cpu`다(같은 `xgboost` 모듈, GPU용 `nvidia-nccl`이 딸려 오지 않는다).

12/9 로컬 비교(운영 BigQuery 읽기 + Feast로 `build_training_set.py`와 같은 방식으로 만든 training set, 운영 실행과 같은 `TRAIN_END`·`DATA_VALID_FROM`·`TRAIN_INCLUDE_SIMULATOR`, `OMP_NUM_THREADS=2`):

| training set | 행 (valid 클릭) | LightGBM valid AUC | XGBoost valid AUC (`max_depth` 4) | 참고: `max_depth` 6 | 시간 LightGBM → XGBoost | 최대 메모리 LightGBM → XGBoost |
|---|---|---|---|---|---|---|
| 12/8 02:30 운영 실행(pctr v7)과 같은 조건 | 64,523 (247) | 0.7621 | **0.7651** | 0.7703 | 10초 → 105초 | 2.6GB → 2.4GB |
| 12/9 02:30 운영 실행(pctr v8)과 같은 조건 | 73,092 (173) | 0.7306 | **0.7385** | 0.6859 | 18초 → 159초 | 2.5GB → 2.3GB |

- LightGBM 값은 운영 MLflow 기록(v7 0.7621, v8 0.7306)과 같다.
- valid 클릭이 247·173건이라 AUC 표준오차가 약 0.02다. 두 모델 차이(+0.003·+0.008)는 이 안이다. 그래서 A/B로 실제 클릭률을 비교한다.
- `max_depth` 6은 날짜마다 크게 흔들려(0.7703·0.6859) 4를 기본으로 뒀다.

## MLflow (선택)

`MLFLOW_TRACKING_URI`가 있으면 실험 기록과 모델 등록을 한다. `MODEL_NAME` 기본값은 `pctr`이고, 등록 뒤 같은 `valid`로 잰 AUC가 이전 champion보다 높을 때만 `champion` alias를 옮긴다. champion이 7일(`--champion-max-age-days`, 임시값)보다 오래되면 AUC 하락이 0.02(`--max-auc-drop`) 안일 때만 옮긴다. 새 모델 AUC가 0.55(`--min-auc`)보다 낮으면 첫 모델이어도 옮기지 않는다(상류 피처가 깨진 모델 차단).

training set에 `simulated` 열이 없으면 등록만 하고 champion은 옮기지 않는다. `simulated` 열은 `training/build_training_set.py`가 실제 로그로 만들 때만 붙인다. 그래서 아래 예시처럼 `--training-set` 없이 로컬 가짜 로그로 학습한 모델은 champion이 되지 않는다.

champion과 피처 열(이름·순서)이 다르면 새 모델을 등록만 하고 champion은 옮기지 않는다. 지금 떠 있는 추론 서버 이미지가 새 열을 읽지 못할 수 있기 때문이다. 피처를 바꿀 때는 학습 이미지 → 새 모델 등록 → 새 추론 서버 이미지 배포 → MLflow에서 그 버전에 champion alias를 직접 옮김 순서로 한다(`pctr`·`pctr_xgb` 둘 다). 다음 `train_pctr` 실행의 `restart_inference_server`가 바뀐 champion을 보고 추론 서버를 재시작한다. 이때 `pctr_xgb@champion`이 옛 피처 열 모델을 가리키면 새 추론 서버는 treatment arm도 LightGBM으로 점수를 내고 실험을 끈다. A/B를 다시 나누려면 `pctr_xgb`의 champion alias도 새 열 모델로 옮긴다. 추론 서버는 시작할 때 control 모델 피처 열이 `serving/matrix.py`와 다르면 뜨지 않는다.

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

1. `train_pctr` Pod: `training/build_training_set.py`로 training set을 만들고 `training/train_lgbm.py`로 학습·등록한다. champion과 비교한다.
   training set은 `clean.served`·`clean.actions`로 label을 만들고 Feast offline에서 served 시점 피처를 붙인다.
   최근 14일, 마지막 24시간은 valid, 끝 3시간은 클릭이 도착하지 않았을 수 있어 뺀다(모두 임시값).
2. `train_pctr_xgb` Pod: 같은 `TRAIN_END`로 training set을 다시 만들고 `training/train_xgb.py`로 학습·등록한다(`pctr_xgb`). `train_pctr`가 성공하거나 skip(96·98·99)됐을 때만 돈다. 실패하면 돌지 않는다.
   training set 쿼리가 하루 두 번 돈다. 12/9 실행 구간 기준 한 번에 약 0.21GB를 읽는다(entity 쿼리 dry run 59.6MB + Feast 원천 표 `feat.article_profile`·`reader_profile`·`reader_activity`·`reader_article` 전체 146MB 상한). 두 번째 Pod 때문에 한 달 약 6GB를 더 읽는다. GCS에 한 번만 쓰고 두 Pod가 같이 읽는 방식은 쓰기 권한과 정리 규칙이 새로 필요해서, 행 수가 늘어 비용이 커지면 바꾼다.
3. `pctr@champion`이나 `pctr_xgb@champion`이 바뀌었으면 추론 서버를 롤링 재시작하고 새 Pod가 준비될 때까지 기다린다.

배포 순서: 학습 이미지를 빌드·등록하고 Airflow Variable `train_work_image`를 새 태그로 바꾼 뒤 DAG를 배포한다. DAG가 먼저 배포되면 `train_pctr_xgb`는 옛 이미지에 `training/train_xgb.py`가 없어 96으로 skip된다. 그날 `train_result`는 skipped, DAG run은 success이고, `train_pctr`·`restart_inference_server`는 평소대로 돈다. 로그에 "train_work_image에 training/train_xgb.py가 없다"가 남는다. 이 가드는 `train_pctr_xgb`에만 있는 임시 가드다. `train_lgbm.py`는 옛 이미지에도 있으므로 `train_pctr`는 스크립트가 없으면 실패한다. 가드는 날짜 제한 없이 돌아서 이미지에서 `train_xgb.py`가 빠지면 매일 조용히 skip되고 treatment arm이 옛 모델에 고정된다. 새 이미지 배포를 확인하면 가드를 지운다.

A/B 첫 설계(`pctr-ab-001`, #85)는 비교에서 진 LightGBM에 `challenger` alias를 붙였다. 지금 A/B는 XGBoost와 비교하므로 `train_lgbm.py`는 `challenger`를 붙이지 않는다. 운영 MLflow `pctr`에는 `champion` alias만 있다(12/9 확인).

| 종료 코드 | 뜻 | Airflow |
|---|---|---|
| 0 | champion을 바꿨다 | 추론 서버 재시작 |
| 96 | 학습 이미지에 `training/train_xgb.py`가 없다(DAG를 이미지보다 먼저 배포한 날, `train_pctr_xgb`만). training set을 만들기 전에 끝난다. 97은 #91 데이터 품질 실패가 쓰므로 피했다 | skipped |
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

같은 독자는 다시 넣지 않고 처음 reason을 남긴다. 예외로, 이미 있는 독자를 `--reason "수집기 ..."`로 다시 등록하면 reason만 `수집기 ... (이전: <옛 reason>)`으로 바꾼다(부하 시험 독자를 나중에 수집기로 쓰는 경우. 이때 그 독자의 과거 노출도 모델별 CTR 표에서 `collector`로 바뀐다. 아래 `clicks` 확정 시점 문단 참고). 표가 없으면 만든다. 학습 쿼리는 이 표를 읽으므로, 처음 배포 전에 한 번 만들어 둬야 한다.

⚠️ 수집기 독자는 **수집을 시작하기 전에** 이 표에 등록한다. 이때 `--reason`은 **`수집기`로 시작**한다(예: `--reason "수집기 12/9 관심사 독자(frontend #75)"`). 학습은 reason과 상관없이 모두 빼지만, 아래 모델별 CTR 표는 이 규칙으로 수집기 독자를 `collector`로 센다. 수집기 조건(`source='simulator'` action)은 action이 한 번도 없는 독자(노출만 받고 action 전송 실패)를 잡지 못한다. 그런 독자의 노출은 label=0으로 학습에 들어간다. 목록 파일의 `reader_ids`가 비어 있으면(실패한 시험) 아무것도 쓰지 않고 끝난다.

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

## 모델별 하루 CTR (`training/ab_report.py`)

온라인에서 모델 버전별 클릭률을 비교하는 표다. `training/sql/ab_ctr_daily.sql` 하나를 실행한다.

- 노출·클릭·제외 기준은 위 학습 쿼리(`training/build_training_set.py`)와 같다. 노출은 `clean.served` 1행, 클릭은 같은 `impression_id`의 `article_open`이다.
- 가상 독자(`model_version='simulator'`)는 항상 뺀다. `clean.excluded_readers` 독자는 수집기 독자가 아니면 뺀다(부하 시험 등).
- 수집기 독자는 `segment='collector'`, 나머지는 `segment='real'`로 나눠 센다. 수집기 독자는 학습에서는 빼지만 실제 모델이 점수를 매긴 노출을 받으므로, 실제 독자가 적을 때 A/B 동작을 이 segment로 본다.
- 수집기 독자는 `excluded_readers`에 있어도 아래 둘 중 하나면 `collector`로 센다. 수집기 독자는 수집 전에 `excluded_readers`에 등록하기 때문이다.

  | 조건 | 어디서 | 잡는 독자 |
  |---|---|---|
  | `clean.actions.source='simulator'` action이 한 번이라도 있다(날짜 하한 없음) | `collector_readers` CTE | action을 보낸 수집기 독자 |
  | `clean.excluded_readers.reason`이 `수집기`로 시작한다 | `excluded` CTE | action이 아직 없는(노출만 받은) 등록 수집기 독자 |

  - 수집기 여부는 독자 단위다. 그래서 12/1 관심사 독자 100명(reason `12/1 관심사 독자 100명(표시 없음, ...)`)은 12/7부터 수집기로 쓰여 `source='simulator'` action이 생겼고, 12/2 노출도 `collector`로 센다.
  - 12/8 기준 운영 `excluded_readers` 519명 중 수집기 독자는 위 100명뿐이고, reason이 `수집기`로 시작하는 행은 아직 없다.
- `date`는 `served_date`(KST)다. 클릭은 `--end-date` 다음 날 action까지 본다. 그래서 오늘 행은 클릭이 덜 들어와 CTR이 낮게 나올 수 있다.
- `model_version`이 NULL인 행은 backend가 `model_version`을 보내지 않은 노출이다.

```bash
GCP_PROJECT_ID=final-project-513508 python training/ab_report.py            # 오늘(KST)까지 최근 7일
GCP_PROJECT_ID=final-project-513508 python training/ab_report.py --dry-run  # 읽을 바이트만 본다
```

결과 열은 `date`, `segment`, `model_version`, `impressions`, `clicks`, `ctr`, `readers`(그 날 노출을 받은 독자 수)다.

`clicks`는 노출 날짜부터 `--end-date` 다음 날(KST)까지 일어난 `article_open`만 센다. 로깅 서버는 받은 시각 앞 24시간 안의 `event_time`을 받으므로(frontend `logging_service/schema.py` `timestamp()`), 클릭을 보는 마지막 날(`--end-date`+1일, `@action_last_date`) 23:59 클릭은 그다음 날(`--end-date`+2일) 23:59까지 들어올 수 있다. 그래서 `--end-date`+2일이 끝나고(`--end-date`+3일 0시 KST) `clean_events`가 따라잡기(매시 실행, lookback 3시간) 전까지는 어느 날 행이든 `clicks`가 늘어날 수 있다(마지막 날 행이 가장 크게). 예: `--end-date 2026-12-07`은 12/8 클릭까지 세고, 12/10 0시 KST 뒤 `clean_events`가 따라잡으면 더 바뀌지 않는다. 그 뒤 같은 인자로 다시 돌리면 값이 같다. 단, `clean.excluded_readers`가 그대로일 때만 그렇다. 독자를 새로 등록하면 그 독자의 과거 노출이 `real`에서 빠진다. 부하 시험 등으로 등록된 독자를 `--reason "수집기 ..."`로 다시 등록하면 수집기 여부가 독자 단위라서 그 독자의 **과거 노출 전부**(수집기로 쓰기 전 부하 시험 노출 포함)가 `collector` 행으로 새로 들어간다. 그래서 부하 시험에 쓴 독자 ID는 되도록 수집기로 다시 쓰지 않는다. 12/8 기준 reason이 `수집기`로 시작하는 행은 없어 지금 리포트에는 영향이 없다.

⚠️ 이 표는 **모델 버전별 관측 CTR**이다. A/B 효과가 아니다. 지금은 독자를 무작위로 나눈 기록(`ab_arm`)이 `clean.served`에 없다. 그래서 같은 날 두 `model_version`이 보여도 champion이 바뀐 시각 앞뒤의 노출이라 시간대와 독자가 다르다. `ab_arm`이 기록되기 전에는 두 행의 CTR 차이를 모델 효과로 해석하지 않는다. 예: 운영 12/8은 `model_version` NULL 행(08:11~23:59 KST, 203명)과 `pctr@7` 행(09:43~20:02 KST, 105명)이 시간대와 독자가 서로 다르다(2026-12-10 조회).

읽는 바이트(운영 dry run): 7일 전체 쿼리는 12/8(`--end-date 2026-12-08`) **17,921,533 bytes(17.1 MiB)**, 12/9 **20,362,102 bytes(19.4 MiB)**다. 그중 `collector_readers`(`clean.actions` 전체 이력, 날짜 하한 없음)만 dry run하면 12/8 **3,388,758 bytes(3.2 MiB)**, 12/9 **3,877,333 bytes(3.7 MiB)**다(12/9 `clean.actions` 68,567행, 11/24~12/9). `collector_readers`는 actions가 쌓이는 만큼 늘어난다(12/8→12/9 약 0.5 MB). 1회 20 MB면 1 TiB의 약 0.002%라서, Looker Studio가 대시보드를 열 때마다 다시 실행해도 지금 규모에서는 비용 문제가 없다. `collector_readers`가 커지면 수집기 독자를 작은 표로 미리 만들어 두고 그 표를 읽게 바꾼다. Looker Studio 연결 전에 `--dry-run`으로 다시 확인한다.

### A/B arm

추론 서버 응답 `ab_arm`은 #85에서 추가 중이다(2026-12-10 기준 머지 전). `clean.served`에는 아직 `ab_arm` 열이 없다. #85가 머지돼도 backend main `app/recommendation.py`(2cfa96a 기준)는 추론 서버 응답 중 `model_version`만 반환 기록(served)에 넣고 `ab_arm`은 넣지 않는다. 그래서 이 리포트는 `model_version`으로만 나눈다. 이 상태에서는 실험이 꺼진 기간(`ab_arm` null, 두 arm 모두 champion으로 점수)과 control arm 노출이 같은 `model_version`이라 서로 구분되지 않는다. backend·로그 담당 쪽에 `ab_arm` 기록을 요청하는 것을 검토 중이다. 로그 쪽에서 열이 생기면 `training/sql/ab_ctr_daily.sql`의 SELECT·GROUP BY·ORDER BY에 `s.ab_arm`을 `segment` 뒤, `model_version` 앞에 넣는다.

### Looker Studio 대시보드

1. 아래 명령으로 Looker Studio용 SQL을 뽑는다. 날짜 매개변수가 `@DS_START_DATE`·`@DS_END_DATE`로 바뀌어 있다.

   ```bash
   GCP_PROJECT_ID=final-project-513508 python training/ab_report.py --print-sql --looker
   ```

2. Looker Studio → 데이터 추가 → BigQuery → 맞춤 쿼리 → 결제 프로젝트 `final-project-513508`를 고른다.
3. SQL을 붙여 넣고 **기간 매개변수 사용 설정**을 켠다. 보고서의 기간 컨트롤이 `served_date` 범위가 된다.
4. 차트는 시계열로 두고 측정기준 `date`, 분류 측정기준 `model_version`을 쓴다. 여러 날을 묶어 볼 때는 `ctr`을 평균하지 말고 계산된 필드 `SUM(clicks) / SUM(impressions)`를 쓴다.
