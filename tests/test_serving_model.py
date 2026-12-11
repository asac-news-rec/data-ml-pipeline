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
        model = self.load(feature_names())
        self.assertEqual(model.version, "lgbm@gcs-7")
        self.assertEqual(model.feature_names(), feature_names())
        self.assertFalse(model.legacy)

    def test_wrong_feature_order_fails(self):
        with self.assertRaises(RuntimeError):
            self.load(list(reversed(feature_names())))

    def test_legacy_position_model_loads(self):
        """position 열이 앞에 있는 옛 모델도 읽고, 그 열 순서를 기억한다."""
        legacy = ["position"] + feature_names()
        model = self.load(legacy)
        self.assertEqual(model.feature_names(), legacy)
        self.assertTrue(model.legacy)

    def test_position_in_wrong_place_fails(self):
        names = feature_names()
        with self.assertRaises(RuntimeError):
            self.load(names[:3] + ["position"] + names[3:])

    def load_mlflow(self, loaded, names, uri="models:/pctr@champion", client=None, loaded_uris=None):
        import sys
        import types
        loaded_booster = loaded if isinstance(loaded, lightgbm.Booster) else loaded.booster_
        loaded_booster.feature_name.return_value = names
        mlflow = types.ModuleType("mlflow")
        mlflow.set_tracking_uri = lambda uri: None
        mlflow.lightgbm = types.ModuleType("mlflow.lightgbm")
        loaded_uris = [] if loaded_uris is None else loaded_uris
        mlflow.lightgbm.load_model = lambda uri: loaded_uris.append(uri) or loaded
        mlflow.models = types.ModuleType("mlflow.models")
        mlflow.models.get_model_info = lambda uri: loaded_uris.append(f"info:{uri}") or SimpleNamespace(
            flavors={"lightgbm": {}, "python_function": {}})
        if client is None:
            client = MagicMock()
            client.get_model_version_by_alias.return_value.version = "7"
        mlflow.MlflowClient = MagicMock(return_value=client)
        env = {"MODEL_URI": uri, "MLFLOW_TRACKING_URI": "http://mlflow"}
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

    def test_alias_resolved_once_and_loaded_by_version(self):
        # alias를 한 번만 조회하고 그 버전을 읽는다. 조회 뒤 alias가 v8로 옮겨져도 읽은 모델과 model_version은 v7로 같다.
        class MovingAliasClient:
            """get_model_version_by_alias를 부를 때마다 alias가 다음 버전으로 옮겨진 것처럼 답한다."""
            def __init__(self):
                self.calls = []

            def get_model_version_by_alias(self, name, alias):
                self.calls.append((name, alias))
                return MagicMock(version=str(6 + len(self.calls)))

        client, loaded_uris = MovingAliasClient(), []
        model = self.load_mlflow(MagicMock(spec=lightgbm.Booster), feature_names(),
                                 uri="models:/pctr@challenger", client=client, loaded_uris=loaded_uris)
        self.assertEqual(client.calls, [("pctr", "challenger")])
        self.assertEqual(loaded_uris, ["info:models:/pctr/7", "models:/pctr/7"])   # flavor 확인도 같은 버전
        self.assertEqual(model.version, "pctr@7")
        self.assertEqual(model.uri, "models:/pctr@challenger")   # serving/ab.py uri_alias가 보는 원래 URI

    def test_pinned_version_uri_is_loaded_as_is(self):
        # 버전 고정 롤백(MODEL_URI=models:/pctr/5)은 alias 조회 없이 그 URI를 읽는다
        client, loaded_uris = MagicMock(), []
        model = self.load_mlflow(MagicMock(spec=lightgbm.Booster), feature_names(),
                                 uri="models:/pctr/5", client=client, loaded_uris=loaded_uris)
        client.get_model_version_by_alias.assert_not_called()
        self.assertEqual(loaded_uris, ["info:models:/pctr/5", "models:/pctr/5"])
        self.assertEqual(model.version, "models:/pctr/5")

    def test_missing_alias_error_reaches_caller(self):
        # alias가 없으면 조회 예외(MlflowException RESOURCE_DOES_NOT_EXIST)가 그대로 나가고 모델은 읽지 않는다.
        # serving/ab.py load_router가 is_missing_alias로 challenger를 fallback 처리한다.
        err = Exception("alias 없음")
        err.error_code = "RESOURCE_DOES_NOT_EXIST"
        client, loaded_uris = MagicMock(), []
        client.get_model_version_by_alias.side_effect = err
        with self.assertRaises(Exception) as ctx:
            self.load_mlflow(MagicMock(spec=lightgbm.Booster), feature_names(),
                             uri="models:/pctr@challenger", client=client, loaded_uris=loaded_uris)
        self.assertIs(ctx.exception, err)
        self.assertEqual(loaded_uris, [])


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

    def test_xgboost_alias_moving_after_lookup_loads_looked_up_version(self):
        """alias를 조회한 직후 학습 DAG가 alias를 옮겨도 flavor 확인·읽기·model_version이 모두 조회한 버전이다."""
        import mlflow.xgboost
        import xgboost as xgb
        from mlflow import MlflowClient

        log = lambda m, **kw: mlflow.xgboost.log_model(m, model_format="json", **kw)  # noqa: E731
        dtrain = xgb.DMatrix(self.x, label=self.y, feature_names=feature_names())
        old = xgb.train({"objective": "binary:logistic", "max_depth": 2}, dtrain, 2)
        new = xgb.train({"objective": "binary:logistic", "max_depth": 3}, dtrain, 8)
        new_version = self.register("pctr_xgb_move", log, new)
        old_version = self.register("pctr_xgb_move", log, old)   # champion = old
        real = MlflowClient.get_model_version_by_alias

        def lookup_then_move(client, name, alias):
            mv = real(client, name, alias)
            client.set_registered_model_alias(name, alias, new_version)   # 조회 직후 alias가 옮겨진다
            return mv

        with patch.object(MlflowClient, "get_model_version_by_alias", lookup_then_move):
            model = M.Model("models:/pctr_xgb_move@champion")
            model.load()
        self.assertEqual(model.version, f"pctr_xgb_move@{old_version}")
        np.testing.assert_allclose(model.predict(self.x[:7]),
                                   old.predict(xgb.DMatrix(self.x[:7], feature_names=feature_names())), rtol=1e-6)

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

    def test_legacy_position_models_load_in_both_flavors(self):
        """position 열을 넣어 학습한 옛 모델(LightGBM·XGBoost)을 MLflow에서 읽고, 1,545열 입력으로 점수를 낸다."""
        import lightgbm as lgb
        import mlflow.lightgbm
        import mlflow.xgboost
        import xgboost as xgb

        legacy = ["position"] + feature_names()
        x = np.hstack([np.ones((len(self.x), 1)), self.x])
        xgb_booster = xgb.train({"objective": "binary:logistic", "max_depth": 2},
                                xgb.DMatrix(x, label=self.y, feature_names=legacy), 3)
        lgb_booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 4},
                                lgb.Dataset(x, label=self.y, feature_name=legacy), 3)
        self.register("pctr_xgb_legacy", lambda m, **kw: mlflow.xgboost.log_model(m, model_format="json", **kw),
                      xgb_booster)
        self.register("pctr_legacy", mlflow.lightgbm.log_model, lgb_booster)
        for uri, flavor, want in (
                ("models:/pctr_xgb_legacy@champion", "xgboost", xgb_booster.inplace_predict(x[:7])),
                ("models:/pctr_legacy@champion", "lightgbm", lgb_booster.predict(x[:7]))):
            with self.subTest(uri=uri):
                model = M.Model(uri)
                model.load()
                self.assertEqual((model.flavor, model.legacy, model.feature_names()), (flavor, True, legacy))
                np.testing.assert_allclose(model.predict(x[:7]), want, rtol=1e-6)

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
