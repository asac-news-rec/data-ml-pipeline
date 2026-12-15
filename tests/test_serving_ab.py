"""A/B 테스트: ab.yaml 검사, reader_id 해시 버킷, arm별 모델 읽기(treatment 모델이 없을 때, MODEL_URI 버전 고정)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    from serving import ab
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")


def write(text: str) -> Path:
    path = Path(tempfile.mkdtemp()) / "ab.yaml"
    path.write_text(text, encoding="utf-8")
    return path


ARMS = """experiment: e
salt: s
arms:
  - {name: control, model: pctr, alias: champion, percent: 50}
  - {name: treatment, model: pctr_xgb, alias: champion, percent: 50}
"""


class MissingAlias(Exception):
    def __init__(self, error_code="INVALID_PARAMETER_VALUE"):
        super().__init__(error_code)
        self.error_code = error_code


class FakeModel:
    """uri별로 성공·실패를 정하는 Model 대역. missing에 든 model@alias는 MLflow에 없는 것으로 본다."""
    loads: list = []

    def __init__(self, uri=None, missing=(), error=None):
        self.uri, self.missing, self.error, self.version = uri, missing, error, None

    def load(self):
        FakeModel.loads.append(self.uri)
        if self.uri and self.uri.removeprefix("models:/") in self.missing:
            raise self.error or MissingAlias()
        self.version = self.uri.removeprefix("models:/") if self.uri else "local@1"


def factory(missing=(), error=None):
    FakeModel.loads = []
    return lambda uri=None: FakeModel(uri, missing, error)


class Config(unittest.TestCase):
    def test_repo_ab_yaml_is_valid(self):
        config = ab.load_config()
        self.assertEqual([arm.uri for arm in config.arms], ["models:/pctr@champion", "models:/pctr_xgb@champion"])
        self.assertEqual(config.experiment, "pctr-ab-002")
        self.assertEqual(sum(arm.percent for arm in config.arms), 100)

    def test_bad_configs_fail(self):
        treatment = "  - {name: treatment, model: pctr_xgb, alias: champion, percent: 50}\n"
        bad = [
            ARMS.replace("percent: 50}\n  -", "percent: 40}\n  -"),        # 합 90
            ARMS.replace("name: treatment", "name: control"),             # 이름 겹침
            ARMS.replace("percent: 50}\n  -", "percent: 50.0}\n  -"),      # 정수 아님
            ARMS.replace("percent: 50}\n  -", "percent: -10}\n  -").replace(treatment, treatment.replace("50", "110")),
            ARMS.replace("salt: s\n", ""),
            "experiment: e\nsalt: s\narms: []\n",
            ARMS.replace("model: pctr_xgb, ", ""),                         # model 없음
            ARMS.replace("model: pctr_xgb, alias: champion", "model: pctr_xgb"),   # alias 없음
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(ValueError):
                ab.load_config(write(text))


class Bucket(unittest.TestCase):
    def test_same_reader_same_bucket_and_salt_reshuffles(self):
        self.assertEqual(ab.bucket("s", "reader-1"), ab.bucket("s", "reader-1"))
        readers = [f"reader-{i}" for i in range(200)]
        self.assertNotEqual([ab.bucket("s", r) for r in readers], [ab.bucket("t", r) for r in readers])

    def test_split_is_close_to_percent(self):
        config = ab.load_config(write(ARMS))
        router = ab.Router(config, {"control": "A", "treatment": "B"})
        picks = [router.pick(f"0193{i:028x}")[0] for i in range(10_000)]
        share = picks.count("control") / len(picks)
        self.assertLess(abs(share - 0.5), 0.02)

    def test_zero_percent_arm_gets_nobody(self):
        config = ab.load_config(write(ARMS.replace("percent: 50}\n  -", "percent: 100}\n  -")
                                      .replace("pctr_xgb, alias: champion, percent: 50", "pctr_xgb, alias: champion, percent: 0")))
        router = ab.Router(config, {"control": "A", "treatment": "B"})
        self.assertEqual({router.pick(f"r{i}")[0] for i in range(1000)}, {"control"})


class LoadRouter(unittest.TestCase):
    def setUp(self):
        self.config = ab.load_config(write(ARMS))

    def load(self, make_model, model_uri="models:/pctr@champion"):
        with patch.dict("os.environ", {"MODEL_URI": model_uri}):
            return ab.load_router(self.config, make_model)

    def test_each_arm_reads_its_model(self):
        """control은 pctr(LightGBM), treatment는 pctr_xgb(XGBoost) 등록 모델을 읽는다."""
        router = self.load(factory())
        self.assertEqual(FakeModel.loads, ["models:/pctr@champion", "models:/pctr_xgb@champion"])
        self.assertEqual(router.versions(), {"control": "pctr@champion", "treatment": "pctr_xgb@champion"})
        self.assertIsNone(router.disabled_reason)
        self.assertEqual({router.pick(f"r{i}")[0] for i in range(200)}, {"control", "treatment"})

    def assert_experiment_off(self, router):
        """대체한 arm이 있으면 실험 전체를 끈다. 모든 독자가 arm=None(실험 미참여)이고 control 모델로 점수를 받는다."""
        self.assertEqual(router.fallback_arms, ("treatment",))
        self.assertIsNotNone(router.disabled_reason)
        self.assertEqual({router.pick(f"r{i}")[0] for i in range(200)}, {None})
        self.assertIs(router.pick("r1")[1], router.models["control"])

    def test_missing_treatment_model_uses_control_model(self):
        """첫 배포(pctr_xgb 미등록·alias 없음): treatment는 control 모델을 쓰고 실험을 끈다."""
        for code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            with self.subTest(code=code), self.assertLogs("uvicorn.error", "WARNING"):
                router = self.load(factory(missing=("pctr_xgb@champion",), error=MissingAlias(code)))
                self.assertIs(router.models["treatment"], router.models["control"])
                self.assertEqual(router.versions()["treatment"], "pctr@champion")
                self.assert_experiment_off(router)

    def test_missing_control_fails(self):
        with self.assertRaises(MissingAlias):
            self.load(factory(missing=("pctr@champion",)))

    def test_mlflow_outage_on_treatment_fails(self):
        """MLflow 장애는 숨기지 않는다. 시작을 멈추고 쿠버네티스가 다시 띄운다."""
        with self.assertRaises(MissingAlias):
            self.load(factory(missing=("pctr_xgb@champion",), error=MissingAlias("INTERNAL_ERROR")))

    def test_treatment_without_xgboost_package_uses_control_model(self):
        """추론 이미지에 xgboost가 없으면 Model.load가 RuntimeError를 낸다. treatment 때문에 서버가 안 뜨면 안 된다."""
        with self.assertLogs("uvicorn.error", "WARNING") as logs:
            router = self.load(factory(missing=("pctr_xgb@champion",),
                                       error=RuntimeError("이미지에 xgboost가 없어 models:/pctr_xgb@champion를 읽지 못한다")))
        self.assertIn("xgboost가 없어", logs.output[0])
        self.assert_experiment_off(router)

    def test_other_import_error_on_treatment_fails(self):
        """Model.load가 바꾸지 않은 ImportError는 숨기지 않는다(이미지 자체가 깨졌다)."""
        with self.assertRaises(ModuleNotFoundError):
            self.load(factory(missing=("pctr_xgb@champion",), error=ModuleNotFoundError("lightgbm")))

    def test_treatment_with_other_features_uses_control_model(self):
        """피처를 바꿔 pctr만 새 열 모델로 옮겼을 때 옛 열 pctr_xgb 때문에 서버가 안 뜨면 안 된다."""
        with self.assertLogs("uvicorn.error", "WARNING"):
            router = self.load(factory(missing=("pctr_xgb@champion",), error=RuntimeError("feature 순서가 다르다")))
        self.assertIs(router.models["treatment"], router.models["control"])
        self.assert_experiment_off(router)

    def real_models(self, names_by_uri):
        """serving/model.py Model의 진짜 열 확인(check_features)을 거치는 모델. MLflow 읽기만 대역이다."""
        from serving.model import Model

        class Loaded(Model):
            def load(self):
                booster = MagicMock()
                booster.feature_name.return_value = names_by_uri[self.uri]
                self.model, self.version = booster, self.uri.removeprefix("models:/")
                self.check_features()
        return Loaded

    def test_legacy_position_arms_keep_experiment_on(self):
        """옛 열(position) 모델은 정상 모델이다. 두 arm이 모두 옛 열이거나 한 arm만 옛 열이어도 실험을 끄지 않는다.

        position 제거 전에 학습한 pctr·pctr_xgb champion이 전부 옛 열이라, 이걸 '피처 열 다름'으로 보면 실험이 꺼진다.
        """
        from serving.matrix import feature_names
        new, old = feature_names(), ["position"] + feature_names()
        control, treatment = "models:/pctr@champion", "models:/pctr_xgb@champion"
        for names, legacy in (({control: old, treatment: old}, {"control": True, "treatment": True}),
                              ({control: old, treatment: new}, {"control": True, "treatment": False}),
                              ({control: new, treatment: old}, {"control": False, "treatment": True}),
                              ({control: new, treatment: new}, {"control": False, "treatment": False})):
            with self.subTest(legacy=legacy):
                router = self.load(self.real_models(names))
                self.assertEqual(router.fallback_arms, ())
                self.assertIsNone(router.disabled_reason)
                self.assertEqual({arm: m.legacy for arm, m in router.models.items()}, legacy)
                self.assertEqual({arm: m.feature_names() for arm, m in router.models.items()},
                                 {"control": names[control], "treatment": names[treatment]})
                self.assertEqual({router.pick(f"r{i}")[0] for i in range(200)}, {"control", "treatment"})

    def test_treatment_with_unknown_columns_still_turns_experiment_off(self):
        """지금 열도 옛 열도 아닌 treatment는 이전처럼 control 모델로 대체하고 실험을 끈다."""
        from serving.matrix import feature_names
        names = {"models:/pctr@champion": ["position"] + feature_names(),
                 "models:/pctr_xgb@champion": ["other"] + feature_names()}
        with self.assertLogs("uvicorn.error", "WARNING"):
            router = self.load(self.real_models(names))
        self.assert_experiment_off(router)

    def test_control_with_other_features_fails(self):
        with self.assertRaises(RuntimeError):
            self.load(factory(missing=("pctr@champion",), error=RuntimeError("feature 순서가 다르다")))

    def test_arms_reading_same_version_turn_experiment_off(self):
        """같은 등록 모델의 두 alias를 읽는 사이에 alias가 옮겨져 두 arm이 같은 버전(pctr@6)이면 실험을 끈다."""
        self.config = ab.load_config(write(ARMS.replace("model: pctr_xgb, alias: champion", "model: pctr, alias: challenger")))

        def make(uri=None):
            model = FakeModel(uri)
            model.load = lambda: setattr(model, "version", "pctr@6")
            return model

        with self.assertLogs("uvicorn.error", "WARNING") as logs:
            router = self.load(make)
        self.assertIn("같은 버전 pctr@6", logs.output[0])
        self.assertIs(router.models["treatment"], router.models["control"])
        self.assert_experiment_off(router)
        self.assertIn("같은 버전", router.disabled_reason)

    def test_same_uri_loads_once(self):
        self.config = ab.load_config(write(ARMS.replace("model: pctr_xgb", "model: pctr")))
        router = self.load(factory())
        self.assertEqual(FakeModel.loads, ["models:/pctr@champion"])
        self.assertIs(router.models["treatment"], router.models["control"])
        self.assertIsNone(router.disabled_reason)   # 설정에서 같은 URI(A/A)를 고른 것은 끄지 않는다

    def test_same_alias_of_different_models_loads_both(self):
        """alias가 같아도(champion) 등록 모델이 다르면 따로 읽는다."""
        router = self.load(factory())
        self.assertIsNot(router.models["treatment"], router.models["control"])

    def test_without_model_uri_all_arms_share_one_model(self):
        router = self.load(factory(), model_uri="")
        self.assertEqual(FakeModel.loads, [None])   # Model()이 MODEL_PATH를 읽는다
        self.assertIs(router.models["treatment"], router.models["control"])

    def test_pinned_model_uri_is_loaded_for_every_arm(self):
        """롤백(MODEL_URI=models:/pctr/5)이나 첫 arm과 다른 URI면 그 URI 하나만 읽고 A/B를 끈다(경고 로그)."""
        for uri in ("models:/pctr/5", "models:/pctr@staging", "models:/pctr_xgb@champion"):
            with self.subTest(uri=uri), self.assertLogs("uvicorn.error", "WARNING"):
                router = self.load(factory(), model_uri=uri)
                self.assertEqual(FakeModel.loads, [uri])
                self.assertIs(router.models["treatment"], router.models["control"])
                version = uri.removeprefix("models:/")
                self.assertEqual(router.versions(), {"control": version, "treatment": version})
                # 롤백 중에는 실험 미참여(arm=None). 어떤 독자든 고정 모델로 점수를 낸다.
                self.assertEqual(router.pinned, uri)
                self.assertIn(uri, router.disabled_reason)
                self.assertEqual({router.pick(f"r{i}")[0] for i in range(200)}, {None})
                self.assertIs(router.pick("r1")[1], router.models["control"])


if __name__ == "__main__":
    unittest.main()
