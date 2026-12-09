"""추론 서버 모델 로드: gs:// 경로, feature 이름 검사, MLflow LightGBM·XGBoost 모델."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    import lightgbm  # noqa: F401
    import numpy as np
    from serving import model as M
    from serving.features import feature_names
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")


class ModelLoad(unittest.TestCase):
    def load(self, names):
        booster = MagicMock()
        booster.feature_name.return_value = names
        with patch.dict(os.environ, {"MODEL_PATH": "gs://b/models/pctr/lgbm.txt", "MODEL_URI": ""}), \
                patch.object(M, "read_gcs", return_value=("tree", 7)) as read, \
                patch("lightgbm.Booster", return_value=booster):
            model = M.Model()
            model.load()
        read.assert_called_once_with("gs://b/models/pctr/lgbm.txt")
        return model

    def test_gcs_version_is_generation(self):
        self.assertEqual(self.load(feature_names()).version, "lgbm@gcs-7")

    def test_wrong_feature_order_fails(self):
        with self.assertRaises(RuntimeError):
            self.load(list(reversed(feature_names())))

    def load_mlflow(self, loaded, names):
        import sys
        import types
        loaded_booster = loaded if isinstance(loaded, lightgbm.Booster) else loaded.booster_
        loaded_booster.feature_name.return_value = names
        mlflow = types.ModuleType("mlflow")
        mlflow.set_tracking_uri = lambda uri: None
        mlflow.lightgbm = types.ModuleType("mlflow.lightgbm")
        mlflow.lightgbm.load_model = lambda uri: loaded
        mlflow.models = types.ModuleType("mlflow.models")
        mlflow.models.get_model_info = lambda uri: SimpleNamespace(flavors={"lightgbm": {}, "python_function": {}})
        mlflow.MlflowClient = MagicMock()
        mlflow.MlflowClient.return_value.get_model_version_by_alias.return_value.version = "7"
        env = {"MODEL_URI": "models:/pctr@champion", "MLFLOW_TRACKING_URI": "http://mlflow"}
        with patch.dict(os.environ, env), patch.dict(sys.modules, {"mlflow": mlflow, "mlflow.lightgbm": mlflow.lightgbm,
                                                            "mlflow.models": mlflow.models}):
            model = M.Model()
            model.load()
        return model

    def test_mlflow_wrong_feature_order_fails(self):
        with self.assertRaises(RuntimeError):
            self.load_mlflow(MagicMock(spec=lightgbm.Booster), list(reversed(feature_names())))

    def test_mlflow_sklearn_model_uses_booster(self):
        loaded = MagicMock()
        model = self.load_mlflow(loaded, feature_names())
        self.assertIs(model.model, loaded.booster_)
        self.assertEqual(model.version, "pctr@7")


class MlflowRegistry(unittest.TestCase):
    """로컬 sqlite MLflow에 실제로 등록한 LightGBM·XGBoost 모델을 models:/이름@champion으로 읽는다."""

    @classmethod
    def setUpClass(cls):
        try:
            import mlflow  # noqa: F401
            import xgboost  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"mlflow·xgboost가 없다: {exc}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = patch.dict(os.environ, {"MLFLOW_TRACKING_URI": f"sqlite:///{cls.tmp.name}/mlflow.db",
                                          "MLFLOW_ARTIFACTS_DESTINATION": f"{cls.tmp.name}/artifacts"})
        cls.env.start()
        rng = np.random.default_rng(0)
        cls.x = rng.normal(size=(400, len(feature_names())))
        cls.x[::5, 20] = np.nan   # cold 임베딩
        cls.y = (cls.x[:, 1] + rng.normal(size=400) > 1).astype(int)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def register(self, name, log, model):
        import mlflow
        from mlflow import MlflowClient

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        mlflow.set_experiment(f"test-{name}")
        with mlflow.start_run():
            info = log(model, name="model", registered_model_name=name)
        MlflowClient().set_registered_model_alias(name, "champion", info.registered_model_version)
        return str(info.registered_model_version)

    def test_xgboost_model_is_read_by_flavor(self):
        import mlflow.xgboost
        import xgboost as xgb

        booster = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                            xgb.DMatrix(self.x, label=self.y, feature_names=feature_names()), 5)
        version = self.register("pctr_xgb", lambda m, **kw: mlflow.xgboost.log_model(m, model_format="json", **kw),
                                booster)
        model = M.Model("models:/pctr_xgb@champion")
        model.load()
        self.assertEqual(model.flavor, "xgboost")
        self.assertEqual(model.version, f"pctr_xgb@{version}")
        scores = model.predict(self.x[:7])
        np.testing.assert_allclose(scores, booster.predict(xgb.DMatrix(self.x[:7], feature_names=feature_names())),
                                   rtol=1e-6)
        self.assertEqual(M.check_scores(scores, 7).shape, (7,))

    def test_lightgbm_model_still_loads(self):
        import lightgbm as lgb
        import mlflow.lightgbm

        booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4},
                            lgb.Dataset(self.x, label=self.y, feature_name=feature_names()), 5)
        version = self.register("pctr", mlflow.lightgbm.log_model, booster)
        model = M.Model("models:/pctr@champion")
        model.load()
        self.assertEqual((model.flavor, model.version), ("lightgbm", f"pctr@{version}"))
        np.testing.assert_allclose(model.predict(self.x[:7]), booster.predict(self.x[:7]))

    def test_xgboost_unreadable_is_runtime_error(self):
        """이미지에 xgboost가 없거나 모델 파일을 못 읽으면 RuntimeError(serving/ab.py가 treatment를 대체하고 실험을 끈다)."""
        import mlflow.xgboost
        import xgboost as xgb

        booster = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                            xgb.DMatrix(self.x, label=self.y, feature_names=feature_names()), 2)
        self.register("pctr_xgb_bad", lambda m, **kw: mlflow.xgboost.log_model(m, model_format="json", **kw), booster)
        with patch.dict(sys.modules, {"xgboost": None}), self.assertRaisesRegex(RuntimeError, "xgboost가 없어"):
            M.Model("models:/pctr_xgb_bad@champion").load()
        with patch.object(mlflow.xgboost, "load_model", side_effect=xgb.core.XGBoostError("bad model")), \
                self.assertRaisesRegex(RuntimeError, "모델 파일을 읽지 못한다"):
            M.Model("models:/pctr_xgb_bad@champion").load()

    def test_xgboost_with_other_feature_order_fails(self):
        import mlflow.xgboost
        import xgboost as xgb

        names = list(reversed(feature_names()))
        booster = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                            xgb.DMatrix(self.x, label=self.y, feature_names=names), 2)
        self.register("pctr_xgb_other", lambda m, **kw: mlflow.xgboost.log_model(m, model_format="json", **kw), booster)
        with self.assertRaises(RuntimeError):
            M.Model("models:/pctr_xgb_other@champion").load()


if __name__ == "__main__":
    unittest.main()
