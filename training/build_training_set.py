"""[파이프라인 구간: 피처 → 학습 데이터] clean 로그와 Feast offline(BigQuery)으로 training set을 만든다.

impression(clean.served) 1건 = 1행. label은 그 impression에 article_open이 있으면 1이다.
피처는 served_at 시점 값만 붙인다(get_historical_features, point-in-time join).

환경변수:
  GCP_PROJECT_ID        BigQuery 프로젝트
  TRAIN_END             학습 데이터의 끝 (Airflow data_interval_end, 시간대 포함 ISO 8601)
  TRAIN_DAYS            며칠치를 볼지 (기본 14, 임시값)
  TRAIN_VALID_HOURS     마지막 몇 시간을 valid로 둘지 (기본 24)
  TRAIN_LABEL_WAIT_HOURS  클릭이 도착할 때까지 기다리는 시간. 이보다 최근 impression은 뺀다 (기본 3)
  CLEAN_BQ_DATASET      기본 clean
  TRAIN_INCLUDE_SIMULATOR  가상 독자(model_version='simulator') 로그를 넣을지. 기본 false = 뺀다.
                        clean.excluded_readers 독자와 수집기 독자(actions source='simulator')는 이 값과 상관없이 뺀다
  DATA_VALID_FROM       이 시각 이후 impression만 쓴다(시험 로그 빼기). build_feast_sources와 같은 Variable.
                        비어 있으면 거르지 않는다. 예: 2026-11-26T14:00:00+09:00
  TRAINING_SET          출력 parquet (기본 features/feast/data/training_set.parquet)
  TRAIN_CALIB_FRACTION  train의 최근 몇 %를 calib으로 둘지 (기본 0.1, train_lgbm.py --calib-fraction 기본값과 같다)
  TRAIN_SEED            fit negative sampling seed (기본 42, train_lgbm.py --seed 기본값과 같다)
  FEAST_FS_YAML, FEAST_REGISTRY_PATH, FEAST_BQ_TEMP_DATASET, VALKEY_HOST  Feast 설정

fit/calib/valid 나누기와 fit negative 1:1 sampling은 Feast 피처를 붙이기 전에 한다(#114).
버릴 negative에 피처 1,545열을 붙이면 학습 Pod 메모리가 넘친다(#112). calib·valid는 줄이지 않는다.
결과 parquet의 part 열(fit/calib/valid)을 train_lgbm.py·train_xgb.py가 그대로 쓴다.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KST = timezone(timedelta(hours=9))
NOT_ENOUGH_CLICKS = 99   # training/train_lgbm.py, dags/train_pctr.py와 같다

# 독자 단위로 빼는 두 가지(#67 정책). 클릭 행뿐 아니라 그 독자의 노출·미클릭(label=0) 행도 같이 빠진다.
#  - excluded_readers 표: 표시 없이 들어온 시험 독자(12/1 관심사 독자 100명, 12/1 부하 시험 독자 등).
#    training/excluded_readers.py로 올린다. 피처(Feast)에는 계속 남는다.
#  - 수집기 독자: actions에 source='simulator'가 있지만 served는 실제 /v1/recommend가 남긴 행
#    (model_version이 'simulator'가 아님). train_include_simulator와 상관없이 항상 뺀다.
#    simulator action이 학습 창 앞에만 있어도 빠지도록 action은 창 시작 전 날짜까지 모두 본다.
#    action이 한 번도 없는 독자(노출만 받고 전송 실패)는 이 조건으로 못 잡는다. 그래서 수집기 독자는
#    수집 전에 excluded_readers에 등록한다(training/README.md).
# DML 가상 독자(ingest/simulate_readers.py)는 served model_version='simulator'라 기존처럼 @include_simulator가 정한다.
QUERY = """
WITH collector_readers AS (
  SELECT DISTINCT reader_id FROM `{clean}.actions`
  WHERE event_date <= @action_last_date AND source = 'simulator'
    AND reader_id IS NOT NULL   -- NULL이 있으면 IN이 NULL을 내서 모든 행이 빠진다
)
SELECT s.impression_id, s.reader_id, s.article_id, s.served_at AS event_timestamp, s.position,
       IF(o.impression_id IS NULL, 0, 1) AS label,
       COALESCE(s.model_version, '') = 'simulator' AS simulated
FROM `{clean}.served` AS s
LEFT JOIN (
  SELECT DISTINCT impression_id FROM `{clean}.actions`
  WHERE event_date BETWEEN @first_date AND @action_last_date
    AND event_type = 'article_open' AND event_time < @action_end
) AS o USING (impression_id)
WHERE s.served_date BETWEEN @first_date AND @last_date
  AND s.served_at >= @start AND s.served_at < @stop
  AND (@include_simulator OR COALESCE(s.model_version, '') != 'simulator')
  AND COALESCE(s.reader_id, '') NOT IN (SELECT reader_id FROM `{clean}.excluded_readers` WHERE reader_id IS NOT NULL)
  AND NOT (COALESCE(s.model_version, '') != 'simulator'
           AND COALESCE(s.reader_id, '') IN (SELECT reader_id FROM collector_readers))
ORDER BY s.served_at, s.reader_id, s.position, s.impression_id
"""


def window(end: datetime, days: int, valid_hours: int, wait_hours: int, since: datetime | None = None) -> dict:
    """served 범위 [start, stop), valid 시작, 파티션 날짜. 파티션은 KST와 UTC 어느 쪽 날짜여도 들어오게 잡는다.

    since(DATA_VALID_FROM)가 start보다 늦으면 start를 since로 당긴다. 그러면 train 구간이 없을 수 있다
    (start >= valid_from). 그때는 short=True로 돌려주고 호출하는 쪽이 학습을 건너뛴다.
    """
    if end.utcoffset() is None:
        raise ValueError("TRAIN_END에 시간대가 없다")
    end = end.astimezone(timezone.utc)
    stop = end - timedelta(hours=wait_hours)
    start = stop - timedelta(days=days)
    valid_from = stop - timedelta(hours=valid_hours)
    if not start < valid_from < stop:
        raise ValueError("TRAIN_VALID_HOURS는 TRAIN_DAYS보다 짧고 0보다 커야 한다")
    short = False
    if since is not None and since > start:
        start = since.astimezone(timezone.utc)
        short = start >= valid_from
    return {"start": start, "stop": stop, "valid_from": valid_from, "action_end": end,
            "first_date": start.date(), "last_date": stop.astimezone(KST).date(),
            "action_last_date": end.astimezone(KST).date(), "short": short}


def entity_frame(rows, valid_from: datetime):
    import pandas as pd

    df = rows.copy()
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)
    df["request_ts"] = (df["event_timestamp"] - pd.Timestamp(0, tz="UTC")).dt.total_seconds()
    df["split"] = ["valid" if t >= valid_from else "train" for t in df["event_timestamp"]]
    df["row_id"] = range(len(df))
    return df


def sample_fit(entity, calib_fraction: float, seed: int):
    """train을 시간순으로 fit/calib으로 나누고, fit의 negative만 클릭 수와 같게 줄인다.

    train_lgbm.py의 split_calibration·sample_negatives를 그대로 쓴다. calib·valid 행은 모두 남긴다.
    남은 행에 part 열(fit/calib/valid)을 붙여 돌려준다. row_id는 바꾸지 않는다.
    """
    import numpy as np
    from train_lgbm import sample_negatives, split_calibration

    fit, calib, valid = split_calibration(entity, calib_fraction)
    y = entity["label"].to_numpy(np.int32)
    keep = np.sort(np.concatenate([sample_negatives(y, np.flatnonzero(fit), seed),
                                   np.flatnonzero(calib), np.flatnonzero(valid)]))
    part = np.where(fit, "fit", np.where(calib, "calib", "valid"))
    return entity.assign(part=part).iloc[keep].reset_index(drop=True)


def query_rows(project: str, dataset: str, w: dict, include_simulator: bool):
    """QUERY를 window(w)의 범위로 돌려 impression 행(label·simulated 포함)을 DataFrame으로 돌려준다.

    training/freshness.py도 같은 label·제외 기준으로 평가 데이터를 만들려고 이 함수를 쓴다.
    """
    from google.cloud import bigquery

    query = QUERY.format(clean=f"{project}.{dataset}")
    types = {"start": "TIMESTAMP", "stop": "TIMESTAMP", "action_end": "TIMESTAMP",
             "first_date": "DATE", "last_date": "DATE", "action_last_date": "DATE"}
    config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter(k, t, w[k]) for k, t in types.items()]
        + [bigquery.ScalarQueryParameter("include_simulator", "BOOL", include_simulator)])
    return bigquery.Client(project=project).query(query, job_config=config).to_dataframe()


def feast_module():
    """features/feast/build_training_set.py. 이 파일과 이름이 같아 다른 모듈이 이 파일을 import했을 때
    sys.modules에서 섞이지 않도록 다른 이름으로 읽는다."""
    import importlib.util

    if "feast_build_training_set" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "feast_build_training_set", ROOT / "features/feast/build_training_set.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["feast_build_training_set"] = module
    return sys.modules["feast_build_training_set"]


def attach_features(entity):
    """Feast offline(FEAST_FS_YAML)에서 served 시점 피처를 붙이고 행 수를 확인한다. row_id 순서로 돌려준다."""
    from feast import FeatureStore

    feast_set = feast_module()
    repo = ROOT / "features/feast/feature_repo"
    store = FeatureStore(repo_path=str(repo), fs_yaml_file=repo / os.environ.get("FEAST_FS_YAML", "feature_store.gcp.yaml"))
    df = feast_set.historical(store, entity).sort_values("row_id").reset_index(drop=True)
    feast_set.check_rows(entity, df)
    return df


def stop_before_features(entity) -> tuple[int, str] | None:
    """Feast 조회 전에 멈출 이유. (종료 코드, 문구) 또는 None.

    valid 구간에 impression·클릭이 0건이거나, impression은 평소만큼 있는데 클릭 비율이 하한보다 낮으면
    수집 중단이다(97, failed). 클릭 부족(99, skip)으로 조용히 넘기지 않는다.
    최근 로그는 있는데 train 구간 impression이 없으면 99(skip)다.
    """
    import data_quality   # 같은 training/ 폴더

    stopped = data_quality.collection_stopped(entity)
    if stopped:
        return data_quality.EXIT_CODE, f"데이터 품질 실패: {stopped}"
    if set(entity["split"]) != {"train", "valid"}:
        return NOT_ENOUGH_CLICKS, "train 구간 impression이 없다. 학습하지 않는다."
    return None


def main() -> None:
    missing = [n for n in ("GCP_PROJECT_ID", "TRAIN_END") if not os.environ.get(n)]
    if missing:
        sys.exit(f"환경변수가 없다: {', '.join(missing)}")
    project = os.environ["GCP_PROJECT_ID"]
    sys.path.insert(0, str(ROOT / "transform"))
    from build_feast_sources import valid_from as parse_valid_from   # Feast 원천 표와 같은 해석

    since = parse_valid_from(os.environ.get("DATA_VALID_FROM"))
    w = window(datetime.fromisoformat(os.environ["TRAIN_END"]), int(os.environ.get("TRAIN_DAYS", "14")),
               int(os.environ.get("TRAIN_VALID_HOURS", "24")), int(os.environ.get("TRAIN_LABEL_WAIT_HOURS", "3")),
               since)
    print(f"로그 시작 시각(DATA_VALID_FROM): {since.isoformat()}")
    if w["short"]:
        print(f"DATA_VALID_FROM 이후로는 valid({w['valid_from']:%m-%d %H:%M} UTC부터) 앞의 train 구간이 없다. "
              "학습하지 않는다.")
        sys.exit(NOT_ENOUGH_CLICKS)
    include = os.environ.get("TRAIN_INCLUDE_SIMULATOR", "false").strip().lower() == "true"
    import data_quality   # 같은 training/ 폴더
    mismatch = data_quality.config_mismatch(include)
    if mismatch:   # BigQuery·Feast 조회 전에 멈춘다
        print(f"데이터 품질 실패: {mismatch}")
        sys.exit(data_quality.EXIT_CODE)
    rows = query_rows(project, os.environ.get("CLEAN_BQ_DATASET", "clean"), w, include)
    entity = entity_frame(rows, w["valid_from"])
    print(f"가상 독자 포함={include}, 가상 독자 {int(entity['simulated'].sum()):,}행")
    print(f"impression {len(entity):,}행, 클릭 {int(entity['label'].sum()):,}, "
          f"{w['start']:%m-%d %H:%M} ~ {w['stop']:%m-%d %H:%M} UTC, split {entity['split'].value_counts().to_dict()}")
    stop = stop_before_features(entity)
    if stop:
        print(stop[1])
        sys.exit(stop[0])

    entity = sample_fit(entity, float(os.environ.get("TRAIN_CALIB_FRACTION", "0.1")),
                        int(os.environ.get("TRAIN_SEED", "42")))
    print("Feast에 넘기는 행(fit은 negative 1:1 sampling 뒤): " + ", ".join(
        f"{k} {int((entity['part'] == k).sum()):,}/{int(entity.loc[entity['part'] == k, 'label'].sum()):,}"
        for k in ("fit", "calib", "valid")))
    df = attach_features(entity)
    out = Path(os.environ.get("TRAINING_SET", ROOT / "features/feast/data/training_set.parquet"))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"저장: {out} {df.shape}")


if __name__ == "__main__":
    main()
