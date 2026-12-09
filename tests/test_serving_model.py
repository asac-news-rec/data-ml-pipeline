"""추론 서버 모델 로드: gs:// 경로와 feature 이름 검사."""
import os
import unittest
from unittest.mock import MagicMock, patch

try:
    import lightgbm  # noqa: F401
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
        if client is None:
            client = MagicMock()
            client.get_model_version_by_alias.return_value.version = "7"
        mlflow.MlflowClient = MagicMock(return_value=client)
        env = {"MODEL_URI": uri, "MLFLOW_TRACKING_URI": "http://mlflow"}
        with patch.dict(os.environ, env), patch.dict(sys.modules, {"mlflow": mlflow, "mlflow.lightgbm": mlflow.lightgbm}):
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
        self.assertEqual(loaded_uris, ["models:/pctr/7"])
        self.assertEqual(model.version, "pctr@7")
        self.assertEqual(model.uri, "models:/pctr@challenger")   # serving/ab.py uri_alias가 보는 원래 URI

    def test_pinned_version_uri_is_loaded_as_is(self):
        # 버전 고정 롤백(MODEL_URI=models:/pctr/5)은 alias 조회 없이 그 URI를 읽는다
        client, loaded_uris = MagicMock(), []
        model = self.load_mlflow(MagicMock(spec=lightgbm.Booster), feature_names(),
                                 uri="models:/pctr/5", client=client, loaded_uris=loaded_uris)
        client.get_model_version_by_alias.assert_not_called()
        self.assertEqual(loaded_uris, ["models:/pctr/5"])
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

if __name__ == "__main__":
    unittest.main()
