"""[파이프라인 구간: 학습 데이터 → 모델 학습] 학습 전에 training set이 평소 모양인지 검사한다.

training/train_lgbm.py가 parquet을 읽은 직후 부른다. 두 단계다.
  0. config_mismatch: training/build_training_set.py가 BigQuery 조회 전에 본다. 기준값은 가상 독자 포함 기준이라,
     train_include_simulator가 그와 다르면 기준이 맞지 않는다는 이유로 바로 멈춘다.
  1. collection_stopped: 클릭 부족 검사(99, skip)보다 먼저. 읽을 열(READ_COLUMNS)이 없으면 형식 변경,
     valid 구간 impression·클릭이 0건이면 수집 중단,
     valid impression은 평소만큼 있는데 클릭 비율이 하한보다 낮으면 클릭 로그 일부 끊김이다.
     training/build_training_set.py도 training set을 만들기 전에 같은 함수로 본다.
  2. check: 클릭 부족 검사 뒤, 학습 전. 기준을 하나라도 벗어나면 DataQualityError를 낸다.
둘 다 학습 Pod가 종료 코드 97(EXIT_CODE)로 끝난다. MLflow 등록도 champion 교체도 일어나지 않고,
Airflow train_pctr task는 재시도 없이 failed가 된다(같은 데이터라 다시 돌려도 같다).

기준값은 12/1~12/8 02:30 KST 실행 8번을 운영 BigQuery에서 다시 잰 값(행·클릭·독자·기사 수)과,
그중 3번(12/1·12/6·12/8)을 같은 코드로 실제 training set까지 만들어 잰 null 비율에서 정했다.
근거 표는 training/README.md 「학습 전 데이터 품질 검사」. 가상 독자 포함(train_include_simulator=true) 기준이다.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 학습 이미지는 저장소 전체를 /app에 둔다
from serving.matrix import is_missing  # noqa: E402  (학습 행렬과 같은 결측 기준: None, NaN, 빈 배열)

# 비어 있으면 안 되는 열. 상류(clean.served·Feast)가 깨진 것이다.
REQUIRED = ["reader_id", "article_id", "event_timestamp", "label", "split", "position", "hour"]
# collection_stopped·measure가 바로 읽는 열. 없으면 KeyError(종료 코드 1, retries만큼 재시도)가 아니라 97로 멈춘다.
# build_training_set.py의 entity(Feast 조회 전)에도 있는 열만 둔다. hour 등은 problems()가 "열이 없다"로 잡는다.
READ_COLUMNS = ["split", "label", "reader_id", "article_id"]
# 피처 열별 null 비율 상한. hist_clicks·hist_exposures·already_*는 null이 '0번'이라 검사하지 않는다.
MAX_NULL = {
    # 기사 피처(article_profile). 8번 모두 0~0.04%였다. 기사 임베딩·메타가 빠지면 커진다.
    "a_emb": 0.05, "category": 0.05, "article_age_h": 0.05,
    # 독자 피처(reader_profile). 클릭 전 독자(cold)라 null이 많다: 12/1 57.5%(피처가 쌓이기 시작한 때), 12/6·12/8 14.8~18.4%.
    # 전부(100%) null이면 원천 표가 깨진 것이다.
    "u_emb": 0.8, "hours_since_last_click": 0.8,
}


@dataclass(frozen=True)
class Limits:
    min_rows: int = 5_000          # 관측 최소 10,906(12/1, 학습 창이 짧던 날)의 약 절반
    min_valid_rows: int = 3_000    # 관측 valid 6,951~8,726의 약 40%. 하루 로그가 끊기면 여기서 걸린다
    min_readers: int = 100         # 관측 193~219명의 약 절반
    min_articles: int = 200        # 관측 506~2,448개
    min_ctr: float = 0.01          # 관측 클릭 비율 train 4.10~4.75%, valid 3.27~4.25%(가상 독자 포함). 각각 본다
    max_ctr: float = 0.20
    max_null: dict = field(default_factory=lambda: dict(MAX_NULL))


EXIT_CODE = 97   # 데이터 품질 실패. dags/train_pctr.py의 NO_RETRY_EXIT_CODES와 같아야 한다
# Limits 기준값을 잰 설정. 실제 독자만 쓰면(false) 12/7~12/9 실행이 valid 클릭 0·1·20건이라 97·99·99로 갈린다
# (training/README.md). 기준이 맞지 않는 상태로 돌지 않게, 다르면 BigQuery 조회 전에 멈춘다.
BASELINE_INCLUDE_SIMULATOR = True
# 상류가 늦기만 했을 때 할 일. 97 실패 문구 끝에 붙인다.
UPSTREAM_LATE = ("상류(load_raw·clean_events)가 늦기만 했다면 데이터가 들어온 뒤 train_pctr task를 downstream 포함으로 Clear해 같은 학습 창으로 다시 돌린다")


class DataQualityError(RuntimeError):
    """training set이 기준을 벗어났다. 학습을 멈춘다."""


def config_mismatch(include_simulator: bool) -> str | None:
    """train_include_simulator가 Limits 기준값을 잰 설정과 다르면 이유를, 같으면 None을 돌려준다."""
    if include_simulator == BASELINE_INCLUDE_SIMULATOR:
        return None
    want = str(BASELINE_INCLUDE_SIMULATOR).lower()
    return (f"train_include_simulator={str(include_simulator).lower()}인데 품질 기준(training/data_quality.py Limits)은 "
            f"{want} 기준이다. Airflow Variable train_include_simulator를 {want}로 되돌리거나, "
            "그 설정으로 기준을 다시 재서 Limits와 BASELINE_INCLUDE_SIMULATOR를 고친다")


def missing_columns(df: pd.DataFrame) -> str | None:
    """READ_COLUMNS 중 없는 열이 있으면 이유를, 다 있으면 None을 돌려준다."""
    missing = [c for c in READ_COLUMNS if c not in df]
    if not missing:
        return None
    return (f"training set에 {', '.join(missing)} 열이 없다. training/build_training_set.py의 QUERY·entity_frame "
            "출력 형식이 바뀌었는지 본다")


def collection_stopped(df: pd.DataFrame, limits: Limits | None = None) -> str | None:
    """로그 수집이 멈췄으면 이유를, 아니면 None을 돌려준다.

    valid 구간(최근 24시간)에 impression이 없거나 클릭이 0건이면 멈춘 것으로 본다.
    valid impression이 평소만큼(min_valid_rows 이상) 있는데 클릭 비율이 min_ctr보다 낮아도 멈춘 것으로 본다
    (클릭 로그 일부 끊김). 이것을 99 앞에서 보지 않으면 valid 클릭 1~19건일 때 99(skip)로 조용히 넘어간다.
    impression도 적고 클릭도 조금 있으면 정상적인 저트래픽으로 보고 None이다(클릭 부족은 호출하는 쪽이 99로 skip한다).
    train 구간만 클릭이 0건이면 None이다. 최근 로그는 들어오고 있다(예: 서비스를 막 시작함).
    """
    limits = limits or Limits()
    missing = missing_columns(df)
    if missing:
        return missing
    valid = df["split"] == "valid"
    if not valid.any():
        return f"valid 구간(최근 24시간) impression이 0건이다. clean.served 적재가 멈췄는지 본다. {UPSTREAM_LATE}"
    rows = int(valid.sum())
    clicks = int(pd.to_numeric(df.loc[valid, "label"], errors="coerce").fillna(0).sum())
    if clicks == 0:
        return (f"valid 구간(최근 24시간) impression {rows:,}건에 클릭이 0건이다. "
                f"clean.actions 적재가 멈췄는지 본다. {UPSTREAM_LATE}")
    if rows >= limits.min_valid_rows and clicks / rows < limits.min_ctr:
        return (f"valid 구간(최근 24시간) impression {rows:,}건에 클릭 {clicks:,}건(클릭 비율 {clicks / rows:.4f})으로 "
                f"하한 {limits.min_ctr}보다 낮다. 클릭 로그 일부가 끊겼는지(clean.actions) 본다")
    return None


def null_ratio(column: pd.Series) -> float:
    if column.empty:
        return 0.0
    if column.dtype == object:
        return float(column.map(is_missing).mean())
    return float(column.isna().mean())


def measure(df: pd.DataFrame) -> dict:
    """검사에 쓰는 값. 통과 여부와 상관없이 로그·MLflow에 남긴다."""
    valid = df["split"] == "valid"
    label = pd.to_numeric(df["label"], errors="coerce")
    stats = {
        "rows": len(df),
        "valid_rows": int(valid.sum()),
        "readers": int(df["reader_id"].nunique()),
        "articles": int(df["article_id"].nunique()),
        "train_ctr": float(label[~valid].mean()) if (~valid).any() else float("nan"),
        "valid_ctr": float(label[valid].mean()) if valid.any() else float("nan"),
    }
    for col in REQUIRED + list(MAX_NULL):
        if col in df:
            stats[f"null_{col}"] = null_ratio(df[col])
    return stats


def problems(df: pd.DataFrame, stats: dict, limits: Limits) -> list[str]:
    """기준을 벗어난 항목을 사람이 읽을 문장으로 돌려준다. 비어 있으면 통과다."""
    out = []
    for key, low in [("rows", limits.min_rows), ("valid_rows", limits.min_valid_rows),
                     ("readers", limits.min_readers), ("articles", limits.min_articles)]:
        if stats[key] < low:
            out.append(f"{key} {stats[key]:,} < 최소 {low:,}")
    for key in ("train_ctr", "valid_ctr"):
        ctr = stats[key]
        if not limits.min_ctr <= ctr <= limits.max_ctr:   # NaN도 여기서 걸린다
            out.append(f"{key} {ctr:.4f}가 범위 [{limits.min_ctr}, {limits.max_ctr}] 밖")
    labels = set(pd.unique(df["label"].dropna()))
    if not labels <= {0, 1}:
        out.append(f"label에 0·1 말고 다른 값이 있다: {sorted(labels)[:5]}")
    for col in REQUIRED + list(limits.max_null):
        if col not in df:
            out.append(f"{col} 열이 없다")
            continue
        ratio, cap = stats[f"null_{col}"], limits.max_null.get(col, 0.0)
        if ratio > cap:
            out.append(f"{col} null 비율 {ratio:.2%} > 상한 {cap:.0%}")
    return out


def check(df: pd.DataFrame, limits: Limits | None = None) -> dict:
    """측정값을 출력하고, 기준을 벗어나면 이유를 모두 출력한 뒤 DataQualityError를 낸다."""
    limits = limits or Limits()
    missing = missing_columns(df)
    if missing:   # measure()가 바로 읽으므로 KeyError 전에 멈춘다
        print(f"데이터 품질 실패: {missing}")
        raise DataQualityError(f"training set이 품질 기준을 벗어나 학습하지 않는다: {missing}")
    stats = measure(df)
    print("데이터 품질: " + ", ".join(
        f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v:,}" for k, v in stats.items()))
    found = problems(df, stats, limits)
    if found:
        for line in found:
            print(f"데이터 품질 실패: {line}")
        raise DataQualityError("training set이 품질 기준을 벗어나 학습하지 않는다: " + "; ".join(found))
    print("데이터 품질 검사 통과")
    return stats
