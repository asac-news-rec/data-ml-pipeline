"""A/B 테스트. reader_id 해시로 독자의 arm을 고르고, arm마다 MLflow 등록 모델(model@alias)로 점수를 낸다.

12/8 멘토링: 같은 LightGBM의 학습 날짜만 다른 champion·challenger는 A/B로 보기 어렵다. 그래서 arm마다 다른 등록 모델
(control = LightGBM pctr, treatment = XGBoost pctr_xgb)을 읽는다. 매일 재학습·champion 교체는 각 모델 안에서 그대로 한다.

비율은 환경 변수가 아니라 serving/ab.yaml에 고정한다(12/5 멘토링). 부하 시험이든 운영이든 같은 비율로 나뉜다.
비율만 바꿔도 이미지를 다시 배포해야 한다.
"""
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

from .model import Model

CONFIG_PATH = Path(__file__).with_name("ab.yaml")
# MLflow가 "alias 없음"에 돌려주는 error_code. training/train_lgbm.py log_mlflow와 같은 기준이다.
MISSING_ALIAS = ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE")
logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True)
class Arm:
    name: str
    model: str   # MLflow 등록 모델 이름(pctr, pctr_xgb)
    alias: str
    percent: int

    @property
    def uri(self) -> str:
        return f"models:/{self.model}@{self.alias}"


@dataclass(frozen=True)
class Config:
    experiment: str
    salt: str
    arms: tuple[Arm, ...]


def load_config(path: Path = CONFIG_PATH) -> Config:
    """ab.yaml을 읽고 검사한다. 틀리면 ValueError(추론 서버는 시작하지 않는다)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not raw.get("experiment") or not raw.get("salt"):
        raise ValueError("ab.yaml에 experiment와 salt가 필요하다")
    if any(not a.get(key) for a in raw.get("arms") or [] for key in ("name", "model", "alias")):
        raise ValueError("ab.yaml arms마다 name, model, alias가 필요하다")
    arms = tuple(Arm(str(a["name"]), str(a["model"]), str(a["alias"]), a["percent"]) for a in raw.get("arms") or [])
    if not arms:
        raise ValueError("ab.yaml에 arms가 없다")
    if len({arm.name for arm in arms}) != len(arms):
        raise ValueError("ab.yaml arms의 name이 겹친다")
    # bool은 int의 하위 클래스라 따로 막는다(percent: true가 1로 읽히지 않게).
    if any(type(arm.percent) is not int or arm.percent < 0 for arm in arms):
        raise ValueError("ab.yaml percent는 0 이상의 정수여야 한다")
    if sum(arm.percent for arm in arms) != 100:
        raise ValueError(f"ab.yaml percent 합이 {sum(arm.percent for arm in arms)}이다. 100이어야 한다")
    return Config(str(raw["experiment"]), str(raw["salt"]), arms)


def bucket(salt: str, reader_id: str) -> int:
    """0~99. 같은 salt·reader_id면 서버·프로세스가 달라도 항상 같다(Python hash()는 프로세스마다 달라 쓰지 않는다)."""
    digest = hashlib.sha256(f"{salt}:{reader_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


class Router:
    """arm 이름 → 모델. pick(reader_id)가 (arm 이름, 모델)을 돌려준다.

    다음 경우는 실험을 끈 상태다. pick()은 arm=None(실험 미참여)과 첫 arm 모델을 돌려준다.
    - pinned: MODEL_URI 버전 고정 롤백
    - fallback_arms: alias가 없거나, 피처 열이 지금 열도 옛 열(position)도 아니거나, 첫 arm과 같은 버전이라 첫 arm 모델로 대체한 arm. 한 arm만 null로 두면 그 arm의 독자만
      빠져 남은 arm과 비교할 대상이 없다. 그래서 하나라도 대체하면 실험 전체를 끈다.
    """

    def __init__(self, config: Config, models: dict, pinned: str | None = None, fallback_arms: tuple = ()):
        self.config = config
        self.models = models
        self.pinned = pinned
        self.fallback_arms = tuple(fallback_arms)
        # 누적 상한: percent [50, 50]이면 bucket 0~49 → 첫 arm, 50~99 → 둘째 arm
        self.bounds, total = [], 0
        for arm in config.arms:
            total += arm.percent
            self.bounds.append((total, arm.name))

    @property
    def disabled_reason(self) -> str | None:
        """실험을 끈 이유. None이면 실험 중이다. /v1/model에 그대로 보인다."""
        if self.pinned:
            return f"MODEL_URI 버전 고정({self.pinned})"
        if self.fallback_arms:
            return f"arm {', '.join(self.fallback_arms)} 모델을 못 읽었거나 첫 arm과 같은 버전이라 첫 arm 모델로 대체"
        return None

    def pick(self, reader_id: str):
        if self.disabled_reason:
            # 모든 독자가 같은 모델로 점수를 받는 동안 arm별 집계에 섞이지 않게 arm을 붙이지 않는다(응답·저장 목록 ab_arm=null).
            return None, self.models[self.config.arms[0].name]
        b = bucket(self.config.salt, reader_id)
        name = next(name for bound, name in self.bounds if b < bound)
        return name, self.models[name]

    def versions(self) -> dict[str, str]:
        return {arm.name: self.models[arm.name].version for arm in self.config.arms}


def is_missing_alias(exc: Exception) -> bool:
    return getattr(exc, "error_code", None) in MISSING_ALIAS


def load_router(config: Config | None = None, make_model=Model) -> Router:
    """arm마다 ab.yaml의 models:/{model}@{alias} 모델을 읽는다.

    - MODEL_URI(MLflow)가 없으면(GCS·로컬 파일) 모델 하나를 모든 arm이 같이 쓴다.
    - MODEL_URI가 첫 arm URI(models:/pctr@champion)가 아니면(models:/pctr/5 같은 버전 고정이나 다른 alias)
      그 URI 모델 하나를 모든 arm이 같이 쓰고 실험을 끈다(pick()이 arm=None, 경고 로그).
      Deployment env만 바꾸는 롤백을 지키려는 것이다.
    - 첫 arm(control) 모델은 꼭 있어야 한다. 없으면 시작하지 않는다.
    - 나머지 arm은 등록 모델·alias가 MLflow에 없거나, 다시 띄워도 못 읽는 모델(serving/model.py Model.load의 RuntimeError:
      피처 열이 serving/matrix.py의 지금 열도 옛 열도 아님, 이미지에 xgboost 없음, xgboost가 모델 파일을 못 읽음)이면 첫 arm 모델로 점수를 내고
      실험을 끈다(fallback_arms, pick()이 arm=None). 첫 배포처럼 pctr_xgb@champion이 아직 없을 때가 이 경우다.
      treatment 하나 때문에 control 배포까지 막히지 않게 하려는 것이다.
      응답 ab_arm이 null이라 arm별 집계에서 빠지고, model_version에는 실제 모델이 실린다.
    - arm끼리 피처 열이 달라도 된다. 옛 열(position이 맨 앞) 모델과 지금 열 모델은 둘 다 정상 모델이다(serving/matrix.py check_names).
      두 arm이 모두 옛 열이거나 한 arm만 옛 열이어도 실험은 켜져 있다. serving/app.py가 arm 모델의 열로 행렬을 만든다.
    - 다른 URI의 arm이 같은 버전을 읽으면(같은 등록 모델의 alias를 arm별로 조회하는 사이에 train_lgbm이 alias를 옮김)
      두 arm 점수가 같으므로 위와 같이 실험을 끈다. 같은 URI를 쓰는 arm(설정상 A/A)은 그대로 둔다.
    - MLflow 장애처럼 그 밖의 실패는 숨기지 않고 시작을 멈춘다(쿠버네티스가 다시 띄운다).
    """
    config = config or load_config()
    base = os.environ.get("MODEL_URI", "").strip()
    if not base:
        model = make_model()
        model.load()
        return Router(config, {arm.name: model for arm in config.arms})

    first = config.arms[0]
    if base != first.uri:
        logger.warning("MODEL_URI=%s가 %s가 아니다. A/B를 끄고 모든 arm이 이 모델로 점수를 낸다", base, first.uri)
        model = make_model(base)
        model.load()
        return Router(config, {arm.name: model for arm in config.arms}, pinned=base)
    by_uri, failed = {}, set()
    for arm in config.arms:
        if arm.uri not in by_uri:
            model = make_model(arm.uri)
            try:
                model.load()
            except Exception as exc:
                # serving/model.py Model.load는 다시 띄워도 못 읽는 모델(피처 열이 지금 열도 옛 열도 아님, xgboost 없음·못 읽음)에
                # RuntimeError를 낸다. 옛 열(position) 모델은 정상으로 읽히므로 여기로 오지 않는다.
                # MlflowException은 RuntimeError가 아니다.
                if arm is first or not (is_missing_alias(exc) or type(exc) is RuntimeError):
                    raise
                logger.warning("%s를 읽지 못했다(%s). arm %s는 %s 모델로 점수를 내고 A/B를 끈다(ab_arm=null)",
                               arm.uri, exc, arm.name, first.name)
                model = by_uri[first.uri]
                failed.add(arm.uri)
            by_uri[arm.uri] = model
    # alias는 arm마다 따로 조회한다(serving/model.py Model._resolve). 같은 등록 모델의 두 alias를 쓰는 설정에서 두 조회 사이에
    # train_lgbm이 alias를 옮기면(champion v6을 읽은 직후 champion=v7·challenger=v6) 다른 URI가 같은 버전을 가리켜
    # 두 arm 점수가 같아진다. 그대로 실험을 켜면 그 노출이 arm별 집계에 섞이므로 대체한 arm처럼 실험을 끈다.
    control = by_uri[first.uri]
    for arm in config.arms[1:]:
        model = by_uri[arm.uri]
        if arm.uri != first.uri and arm.uri not in failed and model.version == control.version:
            logger.warning("%s와 %s가 같은 버전 %s다(alias를 읽는 사이에 옮겨짐). A/B를 끈다(ab_arm=null)",
                           arm.uri, first.uri, control.version)
            by_uri[arm.uri] = control
            failed.add(arm.uri)
    models = {arm.name: by_uri[arm.uri] for arm in config.arms}
    fallback = tuple(arm.name for arm in config.arms if arm.uri in failed)
    return Router(config, models, fallback_arms=fallback)
