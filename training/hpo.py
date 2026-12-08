"""[파이프라인 구간: 모델 학습] LightGBM 하이퍼파라미터를 Optuna TPE(베이즈 최적화)로 찾는다.

training/train_lgbm.py가 부른다. 탐색은 train 안에서만 한다.
- 학습: fit(train의 앞 90%, negative 1:1 sampling 뒤)
- 점수: calib(train의 최근 10%, sampling하지 않음) AUC. 시간 기준 마지막 구간이다.
- valid(champion 비교에 쓰는 마지막 24시간)는 이 모듈에 넘기지 않는다. 탐색이 valid에 맞춰지면
  valid AUC가 실제보다 좋게 나와 champion 비교가 틀어진다.

메모리: fit·calib 행렬은 train_lgbm.py가 이미 만든 것을 그대로 쓴다. lgb.Dataset은 한 번만 만들고
trial마다 다시 쓴다(행렬을 새로 만들지 않는다). trial은 한 번에 하나만 돈다.
시간: trial 수(HPO_TRIALS)와 전체 제한 시간(HPO_TIMEOUT_S) 중 먼저 닿는 쪽에서 멈춘다.
가망 없는 trial은 MedianPruner로 중간에 끊는다.
"""
import time

import numpy as np

# 기본 파라미터를 0번 trial로 먼저 돌린다. 그래서 탐색 결과는 calib AUC가 기본값보다 나쁘지 않다.
TUNED = ["num_leaves", "learning_rate", "min_data_in_leaf", "feature_fraction",
         "bagging_fraction", "lambda_l1", "lambda_l2"]
# base에 없으면 이 값으로 0번 trial을 돈다. LightGBM 기본값은 0이지만 log 범위라 하한 1e-8(사실상 0)을 쓴다.
LGBM_DEFAULTS = {"lambda_l1": 1e-8}
REPORT_EVERY = 10
# LightGBM은 leaf마다 histogram을 캐시한다(기본 무제한). num_leaves 255면 1,545열에서 약 400MB가 더 든다(12/8 측정).
# 학습 Pod limit(5Gi)을 넘지 않게 캐시를 MB 단위로 묶는다. 결과(트리)는 같고 속도만 조금 달라질 수 있다.
HISTOGRAM_POOL_MB = 256   # pruner에 calib AUC를 알리는 boosting round 간격


def suggest(trial) -> dict:
    """탐색 공간. 이름은 LightGBM 원래 이름이다(min_data_in_leaf = min_child_samples)."""
    return {
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.1, 0.8),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-8, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-8, 10.0, log=True),
    }


def pruning_callback(trial, optuna):
    """REPORT_EVERY round마다 calib AUC를 pruner에 알리고, 끊으라면 TrialPruned를 낸다."""
    def callback(env):
        if (env.iteration + 1) % REPORT_EVERY:
            return
        auc = next(score for _, name, score, _ in env.evaluation_result_list if name == "auc")
        trial.report(auc, env.iteration + 1)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return callback


def tune(base: dict, x_fit: np.ndarray, y_fit: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray, *,
         rounds: int, early_stopping: int, trials: int, timeout_s: float, seed: int,
         feature_name: list[str] | None = None) -> tuple[dict, dict]:
    """(찾은 파라미터 전체, 기록용 요약)을 돌려준다.

    x_eval·y_eval은 train 안의 검증 구간(calib)이다. valid를 넘기지 않는다.
    찾은 파라미터 = base에서 TUNED 7개를 바꾸고 histogram_pool_size를 더한 것. objective·seed·num_threads는 base 그대로다.
    """
    import lightgbm as lgb
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # feature_pre_filter=False: min_data_in_leaf를 trial마다 바꿔도 같은 Dataset을 쓸 수 있다.
    names = feature_name or "auto"
    dfit = lgb.Dataset(x_fit, label=y_fit, feature_name=names, params={"feature_pre_filter": False},
                       free_raw_data=False)
    deval = lgb.Dataset(x_eval, label=y_eval, feature_name=names, reference=dfit,
                        params={"feature_pre_filter": False})

    def objective(trial) -> float:
        params = base | suggest(trial) | {"metric": "auc", "verbose": -1, "histogram_pool_size": HISTOGRAM_POOL_MB}
        model = lgb.train(params, dfit, num_boost_round=rounds, valid_sets=[deval], valid_names=["calib"],
                          callbacks=[lgb.early_stopping(early_stopping, verbose=False),
                                     pruning_callback(trial, optuna)])
        trial.set_user_attr("best_iteration", model.best_iteration)
        return float(model.best_score["calib"]["auc"])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, max(trials // 2, 1))),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=REPORT_EVERY * 5),
    )
    study.enqueue_trial({k: base.get(k, LGBM_DEFAULTS.get(k)) for k in TUNED})   # 0번 trial = 기본 파라미터
    start = time.monotonic()
    study.optimize(objective, n_trials=trials, timeout=timeout_s, gc_after_trial=True)
    seconds = time.monotonic() - start

    states = [t.state for t in study.trials]
    first = study.trials[0]
    summary = {
        "hpo_trials": len(study.trials),
        "hpo_complete": states.count(optuna.trial.TrialState.COMPLETE),
        "hpo_pruned": states.count(optuna.trial.TrialState.PRUNED),
        "hpo_seconds": round(seconds, 1),
        "hpo_best_calib_auc": float(study.best_value),
        "hpo_default_calib_auc": float(first.value) if first.value is not None else float("nan"),
        "hpo_best_trial": study.best_trial.number,
    }
    return base | study.best_params | {"histogram_pool_size": HISTOGRAM_POOL_MB}, summary
