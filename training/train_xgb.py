"""[파이프라인 구간: 학습 데이터 → 모델 학습·평가] A/B 테스트 treatment용 XGBoost PCTR 모델을 학습한다.

입력:  features/feast/data/training_set.parquet (label, split 포함, train_lgbm.py와 같은 파일)
출력:  models/xgb.json (gitignore)
실행:  uv run --frozen --extra train python training/train_xgb.py

LightGBM(training/train_lgbm.py, control)과 모델만 다르고 나머지는 같다(12/8 멘토링: A/B는 다른 모델끼리 비교한다).
- 같은 training set, 같은 피처 열(serving/matrix.py), 같은 fit/calib/valid 분할과 fit negative 1:1 sampling
- calib으로 early stopping과 Platt 보정. 보정값은 모델 안에 넣어서 predict()가 보정된 pctr을 낸다
- MLflow 등록 이름은 pctr_xgb(MODEL_NAME으로 바꾼다). champion 교체 규칙(should_promote)도 LightGBM과 같고,
  비교 대상은 pctr_xgb의 이전 champion이다
종료 코드: 0 = 끝(champion을 바꿨거나 MLflow 없음), 97 = 데이터 품질 실패, 98 = champion 유지, 99 = 클릭 부족.
97 검사(training/data_quality.py)는 train_lgbm.py와 같은 순서·같은 함수다.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))   # 학습 이미지는 저장소 전체를 /app에 둔다
sys.path.insert(0, str(HERE))
from serving.matrix import feature_names, to_matrix  # noqa: E402  (추론 서버와 같은 입력 행렬)
import data_quality  # noqa: E402  (같은 training/ 폴더)
from train_lgbm import (DATA_QUALITY_FAILED, NOT_ENOUGH_CLICKS, NOT_PROMOTED, evaluate,  # noqa: E402
                        sample_negatives, should_promote, split_calibration)

DEFAULT_MODEL_NAME = "pctr_xgb"   # serving/ab.yaml treatment arm의 model, dags/train_pctr.py SERVING_ARMS와 같아야 한다


def scorer(booster) -> SimpleNamespace:
    """train_lgbm.evaluate가 부르는 predict(x)를 XGBoost Booster로 맞춘다. 추론 서버(serving/model.py)와 같은 호출이다."""
    return SimpleNamespace(predict=lambda x: booster.inplace_predict(x))


def calibrate(booster, x: np.ndarray, y: np.ndarray):
    """Platt scaling p = sigmoid(a * margin + b)를 모델 안에 넣은 Booster와 (a, b)를 돌려준다.

    margin = logit(base_score) + 모든 트리의 leaf 값 합이다. leaf 값에 a를 곱하고
    base_score를 sigmoid(a * logit(base_score) + b)로 바꾸면 predict()가 바로 보정된 확률을 낸다.
    LightGBM(train_lgbm.calibrate)과 같은 방식이라 추론 서버는 predict만 부른다.
    모델 JSON 구조가 XGBoost 버전마다 다를 수 있어서, 바꾼 모델의 예측이 공식과 같은지 확인하고 다르면 멈춘다.
    """
    import xgboost as xgb
    from sklearn.linear_model import LogisticRegression

    margin = booster.inplace_predict(x, predict_type="margin").reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(margin, y)
    a, b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    if a <= 0:
        raise SystemExit(f"calibration 기울기가 {a:.4f}다. 순위가 뒤집히므로 멈춘다.")

    raw = json.loads(booster.save_raw("json"))
    param = raw["learner"]["learner_model_param"]
    base = float(np.ravel(json.loads(param["base_score"]))[0])   # binary:logistic은 확률로 저장한다("[2.37E-1]")
    for tree in raw["learner"]["gradient_booster"]["model"]["trees"]:
        for node, left in enumerate(tree["left_children"]):
            if left == -1:   # leaf. 값은 split_conditions에 있다(base_weights도 같은 값으로 둔다)
                tree["split_conditions"][node] *= a
                tree["base_weights"][node] *= a
    z = a * np.log(base / (1 - base)) + b
    param["base_score"] = f"[{1 / (1 + np.exp(-z)):.9E}]"
    final = xgb.Booster()
    final.load_model(bytearray(json.dumps(raw).encode()))

    want = 1 / (1 + np.exp(-(a * margin.ravel() + b)))
    gap = float(np.max(np.abs(final.inplace_predict(x) - want)))
    if gap > 1e-4:
        raise SystemExit(f"보정을 넣은 모델의 예측이 Platt 공식과 {gap:.2e} 다르다. XGBoost 모델 형식을 확인한다.")
    return final, a, b


def log_mlflow(booster, params: dict, metrics: dict, x_valid, y_valid, max_age_days: float,
               min_auc: float, max_auc_drop: float, real_data: bool = True) -> bool:
    """기록·등록하고 champion을 새 모델로 옮겼으면 True. 규칙은 train_lgbm.log_mlflow와 같다(challenger는 없다)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        print("MLFLOW_TRACKING_URI가 없어 파일만 저장했다")
        return True
    import mlflow
    import mlflow.xgboost
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT", "pctr"))
    name, client = os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME), MlflowClient()
    old, age_days, note, schema_changed = None, 0.0, "", False
    try:
        champion = client.get_model_version_by_alias(name, "champion")
    except MlflowException as exc:
        # 서버 장애를 "champion 없음"으로 보면 비교 없이 교체된다. 없다는 응답만 넘긴다.
        if exc.error_code not in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            raise
        champion = None
    if champion is not None:
        loaded = mlflow.xgboost.load_model(f"models:/{name}/{champion.version}")
        if list(loaded.feature_names or []) != feature_names():
            schema_changed = True
            note = f"champion v{champion.version}과 피처 열이 다르다. "
        else:
            old = evaluate(scorer(loaded), x_valid, y_valid)
            age_days = (time.time() - champion.creation_timestamp / 1000) / 86400
    promote, reason = should_promote(metrics, old, age_days, max_age_days, min_auc, max_auc_drop)
    if schema_changed:
        promote, reason = False, "새 서빙 이미지 배포 뒤 champion alias를 직접 옮긴다"
    reason = note + reason
    if not real_data:
        promote, reason = False, "training set에 simulated 열이 없다(실제 로그 학습이 아니다). " + reason

    with mlflow.start_run():
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if old:
            mlflow.log_metrics({f"champion_{k}": v for k, v in old.items()})
        mlflow.set_tags({"promoted": promote, "promote_reason": reason, "model_type": "xgboost"})
        info = mlflow.xgboost.log_model(booster, name="model", registered_model_name=name, model_format="json")
    version = str(info.registered_model_version)
    if promote:
        client.set_registered_model_alias(name, "champion", version)
    print(f"MLflow 등록: {name} version={version}, champion 교체={promote} ({reason})")
    return promote


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-set", type=Path,
                        default=ROOT / "features/feast/data/training_set.parquet")
    parser.add_argument("--model-out", type=Path, default=ROOT / "models/xgb.json")
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--early-stopping", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--colsample-bytree", type=float, default=0.3)
    parser.add_argument("--min-child-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calib-fraction", type=float, default=0.1)
    parser.add_argument("--min-clicks", type=int, default=20, help="fit·calib·valid 각각 필요한 최소 클릭 수")
    parser.add_argument("--champion-max-age-days", type=float, default=7.0)
    parser.add_argument("--min-auc", type=float, default=0.55)
    parser.add_argument("--max-auc-drop", type=float, default=0.02)
    parser.add_argument("--skip-quality-check", action="store_true",
                        help="데이터 품질 검사를 건너뛴다(로컬 가짜 로그 실험용. 운영 DAG는 쓰지 않는다)")
    args = parser.parse_args()

    # 데이터 준비는 train_lgbm.py main과 같은 순서·같은 함수다(같은 seed면 같은 행이 뽑힌다).
    df = pd.read_parquet(args.training_set)
    missing = None if args.skip_quality_check else data_quality.missing_columns(df)
    if missing:
        print(f"데이터 품질 실패: {missing}")
        sys.exit(DATA_QUALITY_FAILED)
    if not {"train", "valid"} <= set(df["split"]):
        raise SystemExit(f"split에 train/valid가 없다: {df['split'].value_counts().to_dict()}")

    y = df["label"].to_numpy(np.int32)
    fit, calib, valid = split_calibration(df, args.calib_fraction)
    counts = {k: (int(m.sum()), int(y[m].sum())) for k, m in
              [("fit", fit), ("calib", calib), ("valid", valid)]}
    print("행 수, 클릭 수: " + ", ".join(f"{k} {n:,}/{c:,}" for k, (n, c) in counts.items()))
    stopped = None if args.skip_quality_check else data_quality.collection_stopped(df)
    if stopped:
        print(f"데이터 품질 실패: {stopped}")
        sys.exit(DATA_QUALITY_FAILED)
    if any(c < args.min_clicks or c == n for n, c in counts.values()):
        print(f"클릭이 부족하다(각 {args.min_clicks}건 필요). 학습하지 않는다.")
        sys.exit(NOT_ENOUGH_CLICKS)
    try:
        quality = {} if args.skip_quality_check else data_quality.check(df)
    except data_quality.DataQualityError as exc:
        print(exc)
        sys.exit(DATA_QUALITY_FAILED)

    chosen = sample_negatives(y, np.flatnonzero(fit), args.seed)
    print(f"negative sampling 뒤 fit {len(chosen):,}행 (클릭 {int(y[chosen].sum()):,})")
    calib_idx, valid_idx = np.flatnonzero(calib), np.flatnonzero(valid)
    x_fit, x_calib, x_valid = (to_matrix(df.iloc[i]) for i in (chosen, calib_idx, valid_idx))
    y_fit, y_calib, y_valid = y[chosen], y[calib_idx], y[valid_idx]
    simulated_rows = int(df["simulated"].sum()) if "simulated" in df else -1   # -1 = 실제 로그 학습이 아니다
    del df   # 원본 표(임베딩 list 열)는 행렬을 만든 뒤 쓰지 않는다

    try:
        import xgboost as xgb
    except ImportError as exc:
        raise SystemExit("xgboost가 없다. `uv sync --frozen --extra train`로 설치한다.") from exc

    params = {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "eta": args.learning_rate,
        "max_depth": args.max_depth,
        "colsample_bytree": args.colsample_bytree,   # LightGBM feature_fraction 0.3과 맞춘다
        "subsample": 0.8,
        "min_child_weight": args.min_child_weight,
        "lambda": 1.0,
        "seed": args.seed,
        "nthread": int(os.environ.get("OMP_NUM_THREADS", "0")),   # 0 = 노드 전체 코어
    }
    names = feature_names()
    # cold u_emb의 NaN은 XGBoost 결측 처리에 맡긴다(LightGBM과 같다). QuantileDMatrix는 원본 행렬을 복사하지 않는다.
    dfit = xgb.QuantileDMatrix(x_fit, label=y_fit, feature_names=names)
    dcalib = xgb.QuantileDMatrix(x_calib, label=y_calib, feature_names=names, ref=dfit)
    model = xgb.train(params, dfit, num_boost_round=args.rounds, evals=[(dcalib, "calib")],
                      early_stopping_rounds=args.early_stopping, verbose_eval=50)
    best = model[: model.best_iteration + 1]

    final, a, b = calibrate(best, x_calib, y_calib)
    metrics = evaluate(scorer(final), x_valid, y_valid)
    print(f"best_iteration {model.best_iteration}, calibration a={a:.4f} b={b:.4f}, "
          + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    final.save_model(str(args.model_out))
    print(f"저장: {args.model_out}")
    params |= {"calib_a": a, "calib_b": b, "best_iteration": model.best_iteration,
               "negative_ratio": 1, "fit_rows": len(chosen), "calib_rows": counts["calib"][0],
               "valid_rows": counts["valid"][0],
               "simulated_rows": simulated_rows}
    params |= {f"dq_{k}": v for k, v in quality.items()}
    if not log_mlflow(final, params, metrics, x_valid, y_valid, args.champion_max_age_days,
                      args.min_auc, args.max_auc_drop, real_data=simulated_rows >= 0):
        sys.exit(NOT_PROMOTED)


if __name__ == "__main__":
    main()
