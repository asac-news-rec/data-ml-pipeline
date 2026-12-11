"""A/B 테스트. reader_id 해시로 독자의 arm을 고르고, arm마다 MLflow alias가 가리키는 모델로 점수를 낸다.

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
    alias: str
    percent: int


@dataclass(frozen=True)
class Config:
    experiment: str
    salt: str
    arms: tuple[Arm, ...]


def load_config(path: Path = CONFIG_PATH) -> Config:
    """ab.yaml을 읽고 검사한다. 틀리면 ValueError(추론 서버는 시작하지 않는다)."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    arms = tuple(Arm(str(a["name"]), str(a["alias"]), a["percent"]) for a in raw.get("arms") or [])
    if not raw.get("experiment") or not raw.get("salt"):
        raise ValueError("ab.yaml에 experiment와 salt가 필요하다")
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
    - fallback_arms: alias가 없거나, 피처 열이 다르거나, 첫 arm과 같은 버전이라 첫 arm 모델로 대체한 arm. 한 arm만 null로 두면 그 arm의 독자만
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


def model_name(uri: str) -> str:
    """models:/pctr@champion, models:/pctr/5 → pctr"""
    return uri.removeprefix("models:/").split("@")[0].split("/")[0]


def uri_alias(uri: str) -> str | None:
    """models:/pctr@champion → champion. models:/pctr/5(버전 고정)·models:/pctr → None"""
    text = uri.removeprefix("models:/")
    return text.split("@", 1)[1] if "@" in text else None


def is_missing_alias(exc: Exception) -> bool:
    return getattr(exc, "error_code", None) in MISSING_ALIAS


def load_router(config: Config | None = None, make_model=Model) -> Router:
    """arm마다 모델을 읽는다.

    - MODEL_URI(MLflow)가 없으면(GCS·로컬 파일) 모델 하나를 모든 arm이 같이 쓴다.
    - MODEL_URI가 첫 arm alias(models:/pctr@champion)가 아니면(models:/pctr/5 같은 버전 고정이나 다른 alias)
      그 URI 모델 하나를 모든 arm이 같이 쓰고 실험을 끈다(pick()이 arm=None, 경고 로그).
      Deployment env만 바꾸는 롤백을 지키려는 것이다.
    - 첫 arm(control)의 alias는 꼭 있어야 한다. 없으면 시작하지 않는다.
    - 나머지 arm은 alias가 MLflow에 없거나, 모델 피처 열이 이 서버와 달라 못 읽으면 첫 arm 모델로 점수를 내고
      실험을 끈다(fallback_arms, pick()이 arm=None). 첫 배포처럼 challenger가 아직 없을 때가 이 경우다.
      challenger 하나 때문에 champion 배포까지 막히지 않게 하려는 것이다(피처를 바꿔 champion만 새 열 모델로 옮긴 경우).
      응답 ab_arm이 null이라 arm별 집계에서 빠지고, model_version에는 실제 모델이 실린다.
    - 다른 alias가 같은 버전을 가리키면(arm별 alias 조회 사이에 train_lgbm이 alias를 옮김) 두 arm 점수가 같으므로
      위와 같이 실험을 끈다. 같은 alias를 쓰는 arm(설정상 A/A)은 그대로 둔다.
    - MLflow 장애처럼 그 밖의 실패는 숨기지 않고 시작을 멈춘다(쿠버네티스가 다시 띄운다).
    """
    config = config or load_config()
    base = os.environ.get("MODEL_URI", "").strip()
    if not base:
        model = make_model()
        model.load()
        return Router(config, {arm.name: model for arm in config.arms})

    name, by_alias, failed = model_name(base), {}, set()
    first = config.arms[0]
    if uri_alias(base) != first.alias:
        logger.warning("MODEL_URI=%s가 models:/%s@%s가 아니다. A/B를 끄고 모든 arm이 이 모델로 점수를 낸다",
                       base, name, first.alias)
        model = make_model(base)
        model.load()
        return Router(config, {arm.name: model for arm in config.arms}, pinned=base)
    for arm in config.arms:
        if arm.alias not in by_alias:
            model = make_model(f"models:/{name}@{arm.alias}")
            try:
                model.load()
            except Exception as exc:
                # serving/model.py Model.load는 피처 열이 다르면 RuntimeError를 낸다. MlflowException은 RuntimeError가 아니다.
                if arm is first or not (is_missing_alias(exc) or type(exc) is RuntimeError):
                    raise
                logger.warning("%s@%s를 읽지 못했다(%s). arm %s는 %s 모델로 점수를 내고 A/B를 끈다(ab_arm=null)",
                               name, arm.alias, exc, arm.name, first.name)
                model = by_alias[first.alias]
                failed.add(arm.alias)
            by_alias[arm.alias] = model
    # alias는 arm마다 따로 조회한다(serving/model.py Model._resolve). 두 조회 사이에 train_lgbm이 alias를 옮기면
    # (champion v6을 읽은 직후 champion=v7·challenger=v6) 다른 alias가 같은 버전을 가리켜 두 arm 점수가 같아진다.
    # 그대로 실험을 켜면 그 노출이 arm별 집계에 섞이므로 대체한 arm처럼 실험을 끈다. train_pctr 재시작 뒤 다시 읽는다.
    control = by_alias[first.alias]
    for arm in config.arms[1:]:
        model = by_alias[arm.alias]
        if arm.alias != first.alias and arm.alias not in failed and model.version == control.version:
            logger.warning("%s@%s와 %s@%s가 같은 버전 %s다(alias를 읽는 사이에 옮겨짐). A/B를 끈다(ab_arm=null)",
                           name, arm.alias, name, first.alias, control.version)
            by_alias[arm.alias] = control
            failed.add(arm.alias)
    models = {arm.name: by_alias[arm.alias] for arm in config.arms}
    fallback = tuple(arm.name for arm in config.arms if arm.alias in failed)
    return Router(config, models, fallback_arms=fallback)
