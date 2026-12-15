"""HPO: Optuna 탐색이 train 안(fit·calib)만 쓰고, 끌 수 있고, 기본 파라미터를 0번 trial로 돌리는지."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import lightgbm  # noqa: F401
    import numpy as np
    import optuna  # noqa: F401
    import pandas as pd
    import sklearn  # noqa: F401
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    import hpo
    import train_lgbm as T
except ImportError as exc:
    raise unittest.SkipTest(f"train 묶음이 없다: {exc}")

BASE = {"objective": "binary", "metric": "auc", "learning_rate": 0.05, "num_leaves": 31,
        "feature_fraction": 0.3, "bagging_fraction": 0.8, "bagging_freq": 1, "min_data_in_leaf": 20,
        "lambda_l2": 1.0, "seed": 42, "num_threads": 1, "verbose": -1}


def toy(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * x[:, 0]))).astype(int)
    return x, y


class Tune(unittest.TestCase):
    def test_small_search_returns_full_params(self):
        x, y = toy(1500, 0)
        params, summary = hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=30,
                                   early_stopping=5, trials=3, timeout_s=60, seed=1)
        self.assertEqual(summary["hpo_trials"], 3)
        self.assertEqual(set(params), set(BASE) | {"lambda_l1", "histogram_pool_size"})
        self.assertEqual(params["histogram_pool_size"], hpo.HISTOGRAM_POOL_MB)   # 학습 Pod 메모리 상한
        self.assertEqual(params["objective"], "binary")          # 탐색하지 않는 값은 그대로다
        self.assertEqual(params["seed"], 42)
        self.assertGreaterEqual(summary["hpo_best_calib_auc"], summary["hpo_default_calib_auc"])

    def test_first_trial_is_default_params(self):
        x, y = toy(1500, 1)
        seen = []
        real = hpo.suggest

        def spy(trial):
            seen.append(real(trial))
            return seen[-1]

        with mock.patch.object(hpo, "suggest", spy):
            hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=20, early_stopping=5,
                     trials=2, timeout_s=60, seed=1)
        for key in ["learning_rate", "num_leaves", "feature_fraction", "min_data_in_leaf", "lambda_l2"]:
            self.assertEqual(seen[0][key], BASE[key])
        self.assertEqual(seen[0]["lambda_l1"], 1e-8)   # LightGBM 기본값 0 대신 log 하한

    def test_timeout_stops_early(self):
        x, y = toy(1500, 2)
        _, summary = hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=20,
                              early_stopping=5, trials=1000, timeout_s=0.5, seed=1)
        self.assertLess(summary["hpo_trials"], 1000)

    def test_no_complete_trial_returns_none(self):
        # 제한 시간 0이면 Optuna가 trial을 하나도 돌리지 않는다. study.best_value 예외 대신 None을 돌려준다.
        x, y = toy(1500, 3)
        params, summary = hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=20,
                                   early_stopping=5, trials=5, timeout_s=0, seed=1)
        self.assertIsNone(params)
        self.assertEqual((summary["hpo_trials"], summary["hpo_complete"], summary["hpo_best_trial"]), (0, 0, -1))
        self.assertTrue(np.isnan(summary["hpo_best_calib_auc"]))

    def test_failed_trial_does_not_stop_search(self):
        # trial 1번이 예외를 내도 Optuna가 FAIL로 남기고 나머지 trial을 계속 돈다(catch=(Exception,)).
        x, y = toy(1500, 4)
        real = hpo.suggest

        def flaky(trial):
            if trial.number == 1:
                raise RuntimeError("trial 1 실패")
            return real(trial)

        err = io.StringIO()
        with mock.patch.object(hpo, "suggest", flaky), contextlib.redirect_stderr(err):
            params, summary = hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=20,
                                       early_stopping=5, trials=4, timeout_s=60, seed=1)
        self.assertNotIn("HPO ERROR", err.getvalue())   # 일부만 실패하면 ERROR가 아니다
        self.assertEqual((summary["hpo_trials"], summary["hpo_failed"]), (4, 1))
        self.assertEqual(summary["hpo_complete"] + summary["hpo_pruned"], 3)
        self.assertIsNotNone(params)
        self.assertNotEqual(summary["hpo_best_trial"], 1)

    def test_all_trials_failing_returns_none(self):
        x, y = toy(1500, 5)

        def broken(trial):
            raise RuntimeError("모든 trial 실패")

        err = io.StringIO()
        with mock.patch.object(hpo, "suggest", broken), contextlib.redirect_stderr(err):
            params, summary = hpo.tune(BASE, x[:1000], y[:1000], x[1000:], y[1000:], rounds=20,
                                       early_stopping=5, trials=3, timeout_s=60, seed=1)
        # 모든 trial이 FAIL이면 첫 예외를 ERROR 한 줄로 남긴다(조용히 묻히지 않게)
        self.assertIn("HPO ERROR: 모든 trial이 예외로 실패(3/3), 첫 예외 RuntimeError: 모든 trial 실패", err.getvalue())
        self.assertIsNone(params)
        self.assertEqual((summary["hpo_trials"], summary["hpo_failed"], summary["hpo_complete"]), (3, 3, 0))
        self.assertTrue(np.isnan(summary["hpo_default_calib_auc"]))

    def test_retrain_reproduces_search(self):
        # min_data_in_leaf로 쪼갤 수 없는 희소 피처가 있어도 train_lgbm.fit_and_calibrate가 탐색과 같은 Dataset 설정을 써서
        # 0번 trial 파라미터는 0번 trial, 찾은 파라미터는 best trial의 calib AUC를 그대로 낸다.
        rng = np.random.default_rng(0)
        x = rng.normal(size=(3000, 30))
        x[:, 10:] = np.where(rng.random((3000, 20)) < 0.008, rng.normal(size=(3000, 20)), 0)
        y = (rng.random(3000) < 1 / (1 + np.exp(-2 * x[:, 0] - x[:, 1]))).astype(int)
        fit, ev = (x[:2000], y[:2000]), (x[2000:], y[2000:])
        tuned, summary = hpo.tune(BASE, *fit, *ev, rounds=100, early_stopping=10, trials=6, timeout_s=60, seed=1)
        kw = {"names": [f"f{i}" for i in range(30)], "rounds": 100, "early_stopping": 10}
        for params, key in [(BASE | hpo.LGBM_DEFAULTS, "hpo_default_calib_auc"), (tuned, "hpo_best_calib_auc")]:
            model = T.fit_and_calibrate(params, *fit, *ev, **kw)[0]
            self.assertAlmostEqual(model.best_score["valid_0"]["auc"], summary[key], places=10)


def fake_training_set(path: Path) -> None:
    """serving/matrix.py 열을 가진 작은 training set. 임베딩은 비워 둔다(NaN)."""
    from serving.matrix import HEAD
    rng = np.random.default_rng(0)
    n = 1200
    df = pd.DataFrame({c: rng.normal(size=n) for c in HEAD})
    df["u_emb"], df["a_emb"] = [None] * n, [None] * n
    df["label"] = (rng.random(n) < 1 / (1 + np.exp(-2 * df["hour"] + 1))).astype(int)
    df["event_timestamp"] = pd.date_range("2026-12-01", periods=n, freq="min", tz="UTC")
    df["split"] = ["train"] * 900 + ["valid"] * 300
    df.to_parquet(path)


class TrainWithHpo(unittest.TestCase):
    def run_main(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "ts.parquet"
            fake_training_set(data)
            argv = ["train_lgbm.py", "--training-set", str(data), "--model-out", str(Path(tmp) / "m.txt"),
                    "--rounds", "20", "--early-stopping", "5", "--min-clicks", "5", *extra]
            calls = []
            real = hpo.tune

            def spy(base, x_fit, y_fit, x_eval, y_eval, **kw):
                calls.append({"fit": len(x_fit), "eval": len(x_eval), "trials": kw["trials"]})
                return real(base, x_fit, y_fit, x_eval, y_eval, **kw)

            logged = {}

            def fake_log(model, params, metrics, *a, **kw):
                logged.update(params=params, metrics=metrics)
                return True

            with mock.patch.object(sys, "argv", argv), mock.patch.object(hpo, "tune", spy), \
                    mock.patch.object(T, "log_mlflow", fake_log), \
                    mock.patch.dict("os.environ", {"OMP_NUM_THREADS": "1"}):
                T.main()
        return calls, logged

    def test_search_uses_calib_not_valid(self):
        calls, logged = self.run_main("--hpo-trials", "2")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["trials"], 2)
        self.assertEqual(calls[0]["eval"], 90)      # calib = train 900행의 최근 10%. valid 300행이 아니다
        self.assertLess(calls[0]["fit"], 810)       # fit은 negative sampling 뒤
        metrics = logged["metrics"]
        for key in ["valid_auc", "default_valid_auc", "hpo_best_calib_auc", "hpo_trials"]:
            self.assertIn(key, metrics)
        self.assertEqual(logged["params"]["hpo_trials_max"], 2)

    def test_zero_trials_turns_hpo_off(self):
        calls, logged = self.run_main("--hpo-trials", "0")
        self.assertEqual(calls, [])
        self.assertNotIn("default_valid_auc", logged["metrics"])
        self.assertEqual(logged["params"]["learning_rate"], 0.05)

    def test_env_turns_hpo_off(self):
        with mock.patch.dict("os.environ", {"HPO_TRIALS": "0"}):
            calls, _ = self.run_main()
        self.assertEqual(calls, [])

    def test_bad_timeout_is_rejected_before_training(self):
        for value in ["0", "-1", "inf", "nan"]:
            with self.subTest(value=value), mock.patch.object(T, "fit_and_calibrate") as fit, \
                    mock.patch.dict("os.environ", {"HPO_TIMEOUT_S": value}):
                with self.assertRaises(SystemExit) as ctx:
                    self.run_main("--hpo-trials", "2")
                self.assertEqual(ctx.exception.code, 2)   # argparse 에러
                fit.assert_not_called()
        with mock.patch.object(T, "fit_and_calibrate") as fit, self.assertRaises(SystemExit):
            self.run_main("--hpo-trials", "-1")
        fit.assert_not_called()

    def test_zero_timeout_is_fine_when_hpo_is_off(self):
        with mock.patch.dict("os.environ", {"HPO_TIMEOUT_S": "0"}):
            calls, logged = self.run_main("--hpo-trials", "0")
        self.assertEqual(calls, [])
        self.assertIn("valid_auc", logged["metrics"])

    def test_no_complete_trial_keeps_default_model(self):
        # 어떤 이유로든 끝난 trial이 없으면 예외 없이 기본 파라미터 모델을 저장·등록한다
        real = hpo.tune
        out = io.StringIO()
        with mock.patch.object(hpo, "tune", lambda *a, **kw: real(*a, **kw | {"timeout_s": 0})), \
                contextlib.redirect_stdout(out):
            _, logged = self.run_main("--hpo-trials", "2")
        self.assertIn("끝난 trial이 없어(제한 시간 등, failed 0/", out.getvalue())
        metrics = logged["metrics"]
        self.assertEqual(metrics["hpo_complete"], 0)
        self.assertEqual(metrics["valid_auc"], metrics["default_valid_auc"])
        self.assertEqual(logged["params"]["learning_rate"], 0.05)
        self.assertNotIn("histogram_pool_size", logged["params"])

    def test_failing_trials_keep_default_model(self):
        # trial마다 예외가 나도 학습은 끝까지 가고, 이미 학습한 기본 파라미터 모델을 저장·등록한다
        def broken(trial):
            raise RuntimeError("trial 실패")

        out = io.StringIO()
        with mock.patch.object(hpo, "suggest", broken), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(io.StringIO()):
            _, logged = self.run_main("--hpo-trials", "2")
        self.assertIn("끝난 trial이 없어(모든 trial이 예외로 실패, failed 2/2)", out.getvalue())
        metrics = logged["metrics"]
        self.assertEqual((metrics["hpo_failed"], metrics["hpo_complete"]), (2, 0))
        self.assertEqual(metrics["valid_auc"], metrics["default_valid_auc"])
        self.assertEqual(logged["params"]["learning_rate"], 0.05)
        self.assertNotIn("histogram_pool_size", logged["params"])

    def test_missing_optuna_skips_hpo(self):
        # optuna가 없는 옛 학습 이미지: HPO만 건너뛰고 기본 파라미터로 학습한다
        real_find = T.importlib.util.find_spec
        with mock.patch.object(T.importlib.util, "find_spec",
                               lambda name, *a: None if name == "optuna" else real_find(name, *a)):
            calls, logged = self.run_main("--hpo-trials", "2")
        self.assertEqual(calls, [])
        self.assertNotIn("default_valid_auc", logged["metrics"])


if __name__ == "__main__":
    unittest.main()
