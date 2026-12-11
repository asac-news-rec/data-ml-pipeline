"""PCTR 모델 로드. MLflow models:/pctr@champion(LightGBM)·models:/pctr_xgb@champion(XGBoost), GCS 파일(gs://), 로컬 파일 중 하나.

GCS·로컬 파일은 LightGBM만 읽는다. MLflow 모델은 MLmodel의 flavor(lightgbm·xgboost)를 보고 읽는다.
"""
import os
from pathlib import Path

import numpy as np

from .matrix import check_names, is_legacy


def read_gcs(uri: str) -> tuple[str, int]:
    """gs://버킷/객체의 내용과 generation을 한 번의 읽기로 얻는다."""
    from google.cloud import storage

    bucket, _, name = uri.removeprefix("gs://").partition("/")
    blob = storage.Client().bucket(bucket).blob(name)
    text = blob.download_as_text()
    return text, blob.generation


class Model:
    def __init__(self, uri: str | None = None) -> None:
        # uri를 주면(A/B arm마다 다른 alias) 환경 변수 MODEL_URI 대신 쓴다. serving/ab.py load_router가 준다.
        self.uri = (os.environ.get("MODEL_URI", "") if uri is None else uri).strip()
        self.source = os.environ.get("MODEL_PATH", "models/lgbm.txt").strip()
        self.model = None
        self.flavor = "lightgbm"
        self.version = "unknown"
        self.names: list[str] = []

    def load(self) -> None:
        import lightgbm as lgb

        if self.uri:
            import mlflow
            import mlflow.lightgbm
            import mlflow.models
            from mlflow import MlflowClient

            tracking = os.environ.get("MLFLOW_TRACKING_URI")
            if not tracking:
                raise RuntimeError("MODEL_URI를 쓰려면 MLFLOW_TRACKING_URI가 필요하다")
            mlflow.set_tracking_uri(tracking)
            # alias를 버전으로 한 번만 바꾸고 flavor 확인·읽기 모두 그 버전으로 한다. alias URI를 그대로 쓰고 버전을 따로
            # 조회하면 호출 사이에 학습 DAG가 alias를 옮겼을 때 읽은 모델과 model_version(·flavor)이 달라진다.
            # self.uri(원래 alias URI)는 그대로 둔다. serving/ab.py load_router가 uri_alias(self.uri)로 비교한다.
            load_uri, self.version = self._resolve(MlflowClient())
            if "xgboost" in mlflow.models.get_model_info(load_uri).flavors:
                # 이미지에 xgboost가 없거나 이 xgboost가 모델 파일을 못 읽으면 다시 띄워도 같다. 피처 열 불일치처럼
                # RuntimeError로 바꿔서, treatment arm이면 serving/ab.py load_router가 control 모델로 대체하고 실험을 끈다.
                try:
                    import mlflow.xgboost
                    import xgboost
                except ImportError as exc:
                    raise RuntimeError(f"이미지에 xgboost가 없어 {load_uri}를 읽지 못한다: {exc}") from exc
                # training/train_xgb.py가 Booster로 등록한다. sklearn 방식(XGBClassifier)이면 안의 Booster를 쓴다.
                try:
                    loaded = mlflow.xgboost.load_model(load_uri)
                except xgboost.core.XGBoostError as exc:
                    raise RuntimeError(f"xgboost {xgboost.__version__}가 {load_uri} 모델 파일을 읽지 못한다: {exc}") from exc
                self.model = loaded.get_booster() if hasattr(loaded, "get_booster") else loaded
                self.flavor = "xgboost"
            else:
                loaded = mlflow.lightgbm.load_model(load_uri)
                # sklearn 방식으로 등록한 모델은 predict가 확률이 아니라 0/1이라 안의 Booster를 쓴다.
                self.model = loaded if isinstance(loaded, lgb.Booster) else loaded.booster_
        elif self.source.startswith("gs://"):
            # MLflow 서버가 뜨기 전의 임시 경로. 버전은 GCS 객체 generation이다(덮어쓰면 바뀐다).
            text, generation = read_gcs(self.source)
            self.model = lgb.Booster(model_str=text)
            self.version = f"{Path(self.source).stem}@gcs-{generation}"
        else:
            path = Path(self.source)
            if not path.exists():
                raise FileNotFoundError(f"모델 파일이 없다: {path}")
            self.model = lgb.Booster(model_file=str(path))
            self.version = f"local@{int(path.stat().st_mtime)}"

        self.check_features()

    def check_features(self) -> None:
        """읽은 모델의 열 이름·순서를 확인하고 기억한다. 열 순서가 다르면 점수가 조용히 틀리므로 시작할 때 막는다.

        지금 열(serving/matrix.py HEAD)과 옛 열(position이 맨 앞) 모델만 통과한다. 그 밖은 RuntimeError다
        (serving/ab.py load_router: control이면 시작을 멈추고, treatment면 control 모델로 대체하고 실험을 끈다).
        A/B arm마다 열이 달라도 된다(control 옛 열, treatment 지금 열). serving/app.py가 arm 모델의 열로 행렬을 만든다.
        """
        if self.flavor == "xgboost":
            names = list(self.model.feature_names or [])
        else:
            names = list(self.model.feature_name())
        try:
            check_names(names)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        self.names = names

    def feature_names(self) -> list[str]:
        """이 모델이 받는 열 이름·순서. load()에서 확인해 둔 값이다. to_matrix(online, model.feature_names())로 쓴다."""
        return self.names

    @property
    def legacy(self) -> bool:
        """position 열을 넣어 학습한 옛 모델인가(/v1/model에 보인다)."""
        return is_legacy(self.names)

    def _resolve(self, client) -> tuple[str, str]:
        """(읽을 URI, model_version). models:/pctr@champion → (models:/pctr/7, pctr@7).

        alias가 없으면(models:/pctr/5 같은 버전 고정) URI를 그대로 읽고 model_version도 URI 그대로다.
        alias가 MLflow에 없으면 get_model_version_by_alias가 MlflowException(RESOURCE_DOES_NOT_EXIST)을 낸다.
        mlflow.models.get_model_info(alias URI)도 안에서 같은 호출을 하므로 serving/ab.py is_missing_alias 판단은 같다.
        """
        text = self.uri.removeprefix("models:/")
        if "@" in text:
            name, alias = text.split("@", 1)
            mv = client.get_model_version_by_alias(name, alias)
            return f"models:/{name}/{mv.version}", f"{name}@{mv.version}"
        return self.uri, self.uri

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        if self.flavor == "xgboost":
            # binary:logistic이라 확률이 나온다. 보정(Platt)은 training/train_xgb.py가 모델 안에 넣었다.
            # 열 이름·순서는 load()에서 확인했다. NaN은 결측으로 본다(학습과 같다).
            return self.model.inplace_predict(matrix)
        return self.model.predict(matrix)


def check_scores(scores, count: int) -> np.ndarray:
    """예측이 후보마다 하나씩 있고 모두 0~1인지 본다. 아니면 ValueError(/v1/rank는 503으로 바꾼다)."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (count,):
        raise ValueError(f"예측 모양이 {scores.shape}이다. 후보는 {count}개다")
    # NaN은 비교가 항상 거짓이라 여기서 같이 걸린다.
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("예측에 NaN이거나 0~1 밖인 값이 있다")
    return scores
