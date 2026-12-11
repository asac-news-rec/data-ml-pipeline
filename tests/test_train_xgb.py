"""XGBoost 학습(A/B treatment): 보정을 넣은 모델, LightGBM과 같은 데이터 준비, MLflow pctr_xgb 등록·champion 교체."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import mlflow  # noqa: F401
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
    import xgboost as xgb
    sys.path.insert(0, str(ROOT / "training"))
    import train_xgb as T
    from serving.matrix import DIM, HEAD, feature_names
except ImportError as exc:
    raise unittest.SkipTest(f"train 묶음이 없다: {exc}")


def toy_training_set(path: Path, rows: int = 1200, simulated: bool = True) -> None:
    """build_training_set.py와 같은 열을 가진 작은 training set. hist_clicks가 클수록 클릭이 많다."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.random(rows) for c in HEAD})
    df["position"] = np.arange(rows) % 20 + 1   # training set에는 기록된 노출 자리가 있다. 모델 입력은 아니다
    df["hist_clicks"] = rng.integers(0, 5, rows).astype(float)
    df["u_emb"] = [None if i % 3 == 0 else rng.random(DIM).astype(np.float32) for i in range(rows)]
    df["a_emb"] = [rng.random(DIM).astype(np.float32) for _ in range(rows)]
    df["label"] = (rng.random(rows) < 0.05 + 0.08 * df["hist_clicks"]).astype(int)
    df["event_timestamp"] = pd.date_range("2026-12-01", periods=rows, freq="min", tz="UTC")
    df["split"] = np.where(np.arange(rows) < rows * 0.8, "train", "valid")
    if simulated:
        df["simulated"] = False
    df.to_parquet(path)


class Calibrate(unittest.TestCase):
    def test_calibrated_model_predicts_platt_probability(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(800, 6))
        x[::4, 3] = np.nan
        y = (x[:, 0] + rng.normal(size=800) > 1.2).astype(int)
        names = [f"f{i}" for i in range(6)]
        booster = xgb.train({"objective": "binary:logistic", "max_depth": 3, "eta": 0.3},
                            xgb.DMatrix(x, label=y, feature_names=names), 20)
        final, a, b = T.calibrate(booster, x, y)
        margin = booster.inplace_predict(x, predict_type="margin")
        np.testing.assert_allclose(final.inplace_predict(x), 1 / (1 + np.exp(-(a * margin + b))), atol=1e-5)
        self.assertEqual(final.feature_names, names)
        # 순위는 그대로다(a > 0)
        self.assertTrue((np.argsort(final.inplace_predict(x)) == np.argsort(margin)).mean() > 0.99)

    def test_early_stopped_slice_margin_is_a_times_margin_plus_b(self):
        """main과 같은 흐름(early stopping → best_iteration까지 자름 → calibrate)에서 등식을 margin 단위로 확인한다.

        binary:logistic margin = logit(base_score) + 모든 트리의 leaf 합이다. leaf × a, base_score → sigmoid(a·logit(base)+b)면
        새 margin = a·logit(base) + b + a·leaf 합 = a·margin + b다. b는 모델에 한 번만 더해지는 base_score에만 넣는다.
        """
        import json
        rng = np.random.default_rng(3)
        x = rng.normal(size=(3000, 6))
        x[::5, 2] = np.nan
        y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=3000) > 1.5).astype(int)
        dfit, dcalib = xgb.DMatrix(x[:2000], label=y[:2000]), xgb.DMatrix(x[2000:], label=y[2000:])
        model = xgb.train({"objective": "binary:logistic", "eval_metric": "auc", "eta": 0.05, "max_depth": 4,
                           "subsample": 0.8, "seed": 0}, dfit, 500, evals=[(dcalib, "calib")],
                          early_stopping_rounds=30, verbose_eval=False)
        self.assertLess(model.best_iteration + 1, model.num_boosted_rounds())   # early stopping이 실제로 걸렸다
        best = model[: model.best_iteration + 1]
        raw = json.loads(best.save_raw("json"))
        self.assertEqual(len(raw["learner"]["gradient_booster"]["model"]["trees"]), model.best_iteration + 1)
        base = float(np.ravel(json.loads(raw["learner"]["learner_model_param"]["base_score"]))[0])
        self.assertNotAlmostEqual(base, 0.5, places=2)   # XGBoost가 label 평균으로 잡은 base_score(0.5 아님)

        xc, yc = x[2000:], y[2000:]
        margin = best.inplace_predict(xc, predict_type="margin")
        no_base = xgb.DMatrix(xc)
        no_base.set_base_margin(np.zeros(len(xc)))   # base_score 대신 0을 넣으면 leaf 합만 남는다
        leaf_sum = best.predict(no_base, output_margin=True)
        np.testing.assert_allclose(margin - leaf_sum, np.log(base / (1 - base)), atol=1e-5)

        final, a, b = T.calibrate(best, xc, yc)
        np.testing.assert_allclose(final.inplace_predict(xc, predict_type="margin"), a * margin + b, atol=1e-4)
        np.testing.assert_allclose(final.inplace_predict(xc), 1 / (1 + np.exp(-(a * margin + b))), atol=1e-5)
        self.assertEqual(final.num_boosted_rounds(), model.best_iteration + 1)   # 잘린 트리만 남는다

    def test_negative_slope_stops(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(500, 3))
        y = (x[:, 0] > 0.5).astype(int)
        booster = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                            xgb.DMatrix(x, label=y), 10)
        with self.assertRaises(SystemExit):
            T.calibrate(booster, x, 1 - y)   # label을 뒤집으면 기울기가 음수다


class Main(unittest.TestCase):
    """스크립트 전체를 작은 training set으로 돌린다. MLflow는 로컬 sqlite."""

    def run_main(self, tmp: Path, *extra, simulated=True, mlflow_uri=None):
        data = tmp / "ts.parquet"
        if not data.exists():
            toy_training_set(data, simulated=simulated)
        env = {k: v for k, v in os.environ.items() if k not in ("MLFLOW_TRACKING_URI", "MODEL_NAME")}
        if mlflow_uri:
            env |= {"MLFLOW_TRACKING_URI": mlflow_uri, "MLFLOW_ARTIFACTS_DESTINATION": str(tmp / "artifacts")}
        return subprocess.run(
            [sys.executable, str(ROOT / "training" / "train_xgb.py"), "--training-set", str(data),
             "--model-out", str(tmp / "xgb.json"), "--rounds", "30", "--early-stopping", "10",
             "--min-clicks", "5", "--min-auc", "0.5", *extra],
            capture_output=True, text=True, env=env, cwd=tmp, timeout=600)

    def test_without_mlflow_saves_calibrated_model(self):
        with tempfile.TemporaryDirectory() as d:
            result = self.run_main(Path(d))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("valid_auc", result.stdout)
            booster = xgb.Booster()
            booster.load_model(str(Path(d) / "xgb.json"))
            self.assertEqual(booster.feature_names, feature_names())

    def test_registers_pctr_xgb_and_promotes_like_lgbm(self):
        """첫 실행은 pctr_xgb@champion이 생긴다(0). 같은 데이터로 다시 돌리면 AUC가 같아 champion 유지(98)."""
        from mlflow import MlflowClient
        with tempfile.TemporaryDirectory() as d:
            tmp, uri = Path(d), f"sqlite:///{d}/mlflow.db"
            first = self.run_main(tmp, mlflow_uri=uri)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("MLflow 등록: pctr_xgb version=1, champion 교체=True", first.stdout)
            second = self.run_main(tmp, mlflow_uri=uri)
            self.assertEqual(second.returncode, T.NOT_PROMOTED, second.stdout + second.stderr)
            client = MlflowClient(tracking_uri=uri)
            self.assertEqual(str(client.get_model_version_by_alias("pctr_xgb", "champion").version), "1")
            run = client.get_run(client.get_model_version("pctr_xgb", "2").run_id)
            self.assertEqual(run.data.tags["model_type"], "xgboost")
            self.assertIn("champion_valid_auc", run.data.metrics)

    def test_legacy_position_champion_is_measured_but_not_promoted(self):
        """pctr_xgb champion이 옛 열(position) 모델이면 새 열 모델은 등록만 하고(98), 옛 champion을 같은 valid로 잰다."""
        import mlflow
        import mlflow.xgboost
        from mlflow import MlflowClient
        with tempfile.TemporaryDirectory() as d:
            tmp, uri = Path(d), f"sqlite:///{d}/mlflow.db"
            toy_training_set(tmp / "ts.parquet")
            df = pd.read_parquet(tmp / "ts.parquet")
            legacy = ["position"] + feature_names()
            x = T.to_matrix(df, legacy, request_position=True)
            old = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                            xgb.DMatrix(x, label=df["label"], feature_names=legacy), 5)
            os.environ["MLFLOW_ARTIFACTS_DESTINATION"] = str(tmp / "artifacts")
            self.addCleanup(os.environ.pop, "MLFLOW_ARTIFACTS_DESTINATION", None)
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment("pctr")
            with mlflow.start_run():
                info = mlflow.xgboost.log_model(old, name="model", registered_model_name="pctr_xgb", model_format="json")
            client = MlflowClient(tracking_uri=uri)
            client.set_registered_model_alias("pctr_xgb", "champion", info.registered_model_version)

            result = self.run_main(tmp, mlflow_uri=uri)
            self.assertEqual(result.returncode, T.NOT_PROMOTED, result.stdout + result.stderr)
            self.assertIn("alias를 직접 옮긴다", result.stdout)
            self.assertEqual(str(client.get_model_version_by_alias("pctr_xgb", "champion").version), "1")
            run = client.get_run(client.get_model_version("pctr_xgb", "2").run_id)
            for key in ("valid_auc", "champion_valid_auc", "champion_logged_position_valid_auc"):
                self.assertIn(key, run.data.metrics)
            new = xgb.Booster()
            new.load_model(str(tmp / "xgb.json"))
            self.assertEqual(new.feature_names, feature_names())   # 새 모델은 position 없이 학습한다

    def test_without_simulated_column_only_registers(self):
        from mlflow import MlflowClient
        with tempfile.TemporaryDirectory() as d:
            tmp, uri = Path(d), f"sqlite:///{d}/mlflow.db"
            result = self.run_main(tmp, simulated=False, mlflow_uri=uri)
            self.assertEqual(result.returncode, T.NOT_PROMOTED, result.stdout + result.stderr)
            self.assertEqual(MlflowClient(tracking_uri=uri).get_registered_model("pctr_xgb").aliases, {})

    def test_not_enough_clicks_exits_99(self):
        with tempfile.TemporaryDirectory() as d:
            result = self.run_main(Path(d), "--min-clicks", "10000")
            self.assertEqual(result.returncode, T.NOT_ENOUGH_CLICKS, result.stdout + result.stderr)


class SameDataAsLgbm(unittest.TestCase):
    def test_reuses_lgbm_split_and_sampling(self):
        import train_lgbm
        self.assertIs(T.split_calibration, train_lgbm.split_calibration)
        self.assertIs(T.sample_negatives, train_lgbm.sample_negatives)
        self.assertIs(T.should_promote, train_lgbm.should_promote)

    def test_model_name_matches_ab_yaml(self):
        import yaml
        config = yaml.safe_load((ROOT / "serving" / "ab.yaml").read_text(encoding="utf-8"))
        self.assertEqual(config["arms"][1]["model"], T.DEFAULT_MODEL_NAME)


if __name__ == "__main__":
    unittest.main()
