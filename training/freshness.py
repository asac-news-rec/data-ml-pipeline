"""[파이프라인 구간: 모델 평가] 모델 신선도 벤치마크. 등록된 pctr 버전을 학습 뒤 날짜의 로그로 다시 평가한다.

목적: champion 교체 기준 --champion-max-age-days(training/train_lgbm.py, 임시값 7일)를 정할 근거를 만든다.
"모델이 만들어지고 며칠 지나면 AUC가 얼마나 떨어지는가"를 버전 × 경과일 표로 낸다.

평가 데이터는 training/build_training_set.py와 같은 쿼리(label, 시험 독자·수집기 독자 제외,
TRAIN_INCLUDE_SIMULATOR)와 같은 Feast point-in-time join으로 만든다. 입력 행렬은 serving/matrix.py를 쓴다.

경과일: impression served_at - 모델 버전 creation_timestamp를 24시간 단위로 내림한 값이다.
training/train_lgbm.py가 champion 나이(age_days)를 재는 방법과 같다. 0 = 만들어진 뒤 첫 24시간.
학습 데이터 끝(served < TRAIN_END - label wait)이 아니라 등록 시각 기준이다. dags/train_pctr.py는 TRAIN_END가
02:30 KST(data_interval_end)라 학습 데이터가 23:30 KST에 끝나고 02:3x에 등록되므로, 0일은 학습 데이터 끝
약 3시간 뒤부터다. 늦게 다시 돌리거나 예전 run을 다시 등록한 버전은 그만큼 경과일이 데이터 나이보다 작게 잡힌다.
같은 행에서 그때 가장 최근 버전(fresh)의 AUC도 같이 재서 차이(delta_auc)를 낸다. 날마다 데이터가 달라
AUC 절대값이 흔들리므로, 같은 행끼리 비교한 delta_auc를 기준으로 본다.
fresh 후보는 --versions와 상관없이 등록된 전체 버전 중 학습 valid AUC >= --min-auc인 버전이다.
fresh는 "품질 하한만 넘으면 매일 새 버전으로 바꾸는" 경우다. training/train_lgbm.py should_promote의
champion AUC 비교·max_auc_drop은 반영하지 않아 실제 champion과 다를 수 있다(새 버전이 champion보다 낮아
교체되지 않은 구간). 그래서 delta_auc는 "그때 가장 최근 버전 대신 이 버전을 계속 썼을 때의 AUC 차이"다.
--versions는 표에 낼 버전만 정한다.

--eval-set 캐시는 생성 조건을 parquet schema metadata에 함께 넣어 한 파일로 원자적으로 저장하고,
다시 쓸 때 지금 조건과 다르면 멈춘다. --eval-set을 쓰면 --start·--end가 필요하다.

실행 (MLflow는 bastion 포트포워딩 등으로 열어 둔다):
  GCP_PROJECT_ID=final-project-513508 FEAST_REGISTRY_PATH=gs://.../feast/registry.pb \\
  FEAST_BQ_TEMP_DATASET=dev_yoonmo MLFLOW_TRACKING_URI=http://localhost:5000 \\
  python training/freshness.py --versions 1-7 --start 2026-12-01T02:30+09:00 --end 2026-12-08T15:00+09:00 \\
    --eval-set /tmp/eval.parquet --out-dir /tmp/freshness

결과: <out-dir>/freshness.csv (버전·경과일별 한 행), <out-dir>/freshness.md (표)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from serving.matrix import feature_names, to_matrix  # noqa: E402
from training import build_training_set as B  # noqa: E402

KST = timezone(timedelta(hours=9))


def parse_versions(text: str | None, available: list[int]) -> list[int]:
    """"1-3,5" → [1, 2, 3, 5]. 비어 있으면 등록된 버전 전부."""
    if not text:
        return sorted(available)
    out = set()
    for part in text.split(","):
        lo, _, hi = part.strip().partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    missing = out - set(available)
    if missing:
        raise SystemExit(f"등록되지 않은 버전: {sorted(missing)}")
    return sorted(out)


def eval_window(start: datetime, end: datetime, wait_hours: int) -> dict:
    """build_training_set.QUERY 파라미터. served [start, end - wait), 클릭은 end까지 본다.

    파티션 날짜는 build_training_set.window()처럼 UTC 시작 날짜 ~ KST 끝 날짜로 넉넉히 잡는다.
    """
    if start.utcoffset() is None or end.utcoffset() is None:
        raise ValueError("--start, --end에 시간대가 없다")
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    stop = end - timedelta(hours=wait_hours)
    if not start < stop:
        raise ValueError("평가 구간이 비었다(start >= end - label wait)")
    return {"start": start, "stop": stop, "action_end": end, "valid_from": stop,
            "first_date": start.date(), "last_date": stop.astimezone(KST).date(),
            "action_last_date": end.astimezone(KST).date()}


def matrix_for(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """그 모델의 피처 열 순서로 행렬을 만든다. 지금 열과 같으면 to_matrix, 다르면 옛 열 처리(LEGACY)를 쓴다."""
    if list(names) == feature_names():
        return to_matrix(df)
    try:
        return to_matrix(df, list(names))   # serving/matrix.py에 옛 모델 열 처리가 있을 때
    except TypeError as exc:
        raise ValueError("모델 피처 열이 serving/matrix.py와 다르고 옛 열 처리도 없다") from exc


def predict_all(df: pd.DataFrame, models: list[dict]) -> dict[int, np.ndarray]:
    """버전별 예측. 피처 열이 같은 모델끼리는 행렬을 한 번만 만든다."""
    cache: dict[tuple, np.ndarray] = {}
    out = {}
    for m in models:
        names = tuple(m["booster"].feature_name())
        if names not in cache:
            cache[names] = matrix_for(df, list(names))
        out[m["version"]] = np.asarray(m["booster"].predict(cache[names]), dtype=float)
    return out


def _metrics(y: np.ndarray, p: np.ndarray, min_clicks: int) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    clicks = int(y.sum())
    ok = clicks >= min_clicks and len(y) - clicks >= min_clicks
    auc = float(roc_auc_score(y, p)) if ok else np.nan
    return {"rows": int(len(y)), "clicks": clicks, "ctr": float(y.mean()) if len(y) else np.nan,
            "mean_pctr": float(p.mean()) if len(y) else np.nan, "auc": auc,
            "auc_se": auc_se(auc, clicks, len(y) - clicks) if ok else np.nan,
            "logloss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1])) if ok else np.nan}


def auc_se(auc: float, pos: int, neg: int) -> float:
    """Hanley & McNeil(1982) AUC 표준오차. 날마다 AUC가 흔들리는 폭이 우연인지 가늠하는 데 쓴다."""
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    var = (auc * (1 - auc) + (pos - 1) * (q1 - auc * auc) + (neg - 1) * (q2 - auc * auc)) / (pos * neg)
    return float(np.sqrt(max(var, 0.0)))


def passes_min_auc(m: dict, min_auc: float) -> bool:
    """학습 valid AUC가 min_auc 이상인지. 없거나 NaN이면 False(train_lgbm.should_promote도 NaN을 막는다)."""
    auc = m.get("valid_auc")
    return auc is not None and bool(auc >= min_auc)


def fresh_candidates(models: list[dict], min_auc: float) -> list[dict]:
    """fresh(그때 최신) 비교 기준 후보. 품질 하한을 넘어 champion이 될 수 있던 버전만 남긴다."""
    return [m for m in models if passes_min_auc(m, min_auc)]


def reachable_candidates(candidates: list[dict], start, stop) -> list[dict]:
    """served [start, stop)에서 fresh가 될 수 있는 후보만 남긴다. 나머지는 내려받거나 predict할 필요가 없다.

    start 시점에 이미 있던 후보 중 가장 최근 1개와, start < created < stop인 후보다.
    """
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    order = sorted(candidates, key=lambda m: (m["created"], m["version"]))
    before = [m for m in order if m["created"] <= start]
    return before[-1:] + [m for m in order if start < m["created"] < stop]


def fresh_predictions(when: pd.Series, models: list[dict], preds: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """행마다 그 served 시각에 가장 최근이던 버전(created <= served_at)의 예측과 그 버전 번호.

    models에는 fresh 후보(fresh_candidates)를 넘긴다. 매일 재학습해서 늘 최신 버전을 쓰는 경우의 예측이다.
    그때 있던 후보가 없으면 NaN·0이다.
    """
    p, which = np.full(len(when), np.nan), np.zeros(len(when), dtype=int)
    for m in sorted(models, key=lambda m: (m["created"], m["version"])):
        later = (when >= m["created"]).to_numpy()
        p[later], which[later] = preds[m["version"]][later], m["version"]
    return p, which


def freshness_table(df: pd.DataFrame, models: list[dict], preds: dict[int, np.ndarray],
                    min_clicks: int = 20, candidates: list[dict] | None = None) -> pd.DataFrame:
    """버전 × 경과일 표(긴 형식). models: 표에 낼 버전 [{"version", "created"(UTC Timestamp), ...}].

    candidates: fresh 비교 기준 후보(없으면 models). preds에는 models와 candidates 모두의 예측이 있어야 한다.
    같은 칸의 행을 행마다 그때 가장 최근 후보(fresh)로 점수 매긴 AUC도 재서 delta_auc = auc - fresh_auc를 낸다.
    칸에 fresh 후보가 아직 없던 행이 섞이면 fresh가 있는 행만으로 양쪽 AUC를 다시 재서 delta_auc를 낸다(fresh_rows).
    auc·self_drift는 그래도 칸 전체 행(rows) 기준이다. fresh가 있는 행의 클릭·미클릭이 min_clicks보다 적으면
    delta_auc가 비고, 그 칸은 경과일별 요약에서 빠진다. 품질 하한을 넘는 버전은 자기 자신이 후보라 이런 칸이 없다.
    """
    when = pd.to_datetime(df["event_timestamp"], utc=True)
    y = df["label"].to_numpy(int)
    fresh_p, fresh_v = fresh_predictions(when, models if candidates is None else candidates, preds)
    has_fresh = ~np.isnan(fresh_p)
    rows = []
    for m in models:
        age = (when - m["created"]).dt.total_seconds() // 86400
        for k in sorted(int(a) for a in pd.unique(age[age >= 0])):
            mask = (age == k).to_numpy()
            begin = m["created"] + pd.Timedelta(days=k)
            row = {"version": m["version"], "age_days": k, "from_kst": begin.tz_convert(KST).strftime("%m-%d %H:%M"),
                   "fresh_versions": "/".join(f"v{v}" for v in sorted(set(fresh_v[mask])) if v)}
            own = preds[m["version"]]
            row |= _metrics(y[mask], own[mask], min_clicks)
            both = mask & has_fresh
            row["fresh_rows"] = int(both.sum())
            row["fresh_auc"] = _metrics(y[both], fresh_p[both], min_clicks)["auc"] if both.any() else np.nan
            same = row["auc"] if row["fresh_rows"] == row["rows"] else _metrics(y[both], own[both], min_clicks)["auc"]
            row["delta_auc"] = same - row["fresh_auc"]
            rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        # 같은 버전의 경과일 0 AUC 대비 변화. 날마다 데이터가 달라 흔들리지만 모델 품질 차이는 섞이지 않는다.
        first = table[table["age_days"] == 0].set_index("version")["auc"]
        table["self_drift"] = table["auc"] - table["version"].map(first)
    return table


def to_markdown(table: pd.DataFrame, models: list[dict], min_auc: float = 0.55,
                candidates: list[dict] | None = None) -> str:
    """버전 × 경과일 AUC·행 수·delta_auc·self_drift 표와 경과일별 요약.

    요약에서는 학습 때 valid AUC가 min_auc(training/train_lgbm.py --min-auc) 미만이거나 없어 champion이 될 수
    없던 버전을 뺀다. candidates를 주면 fresh 비교 기준 후보 목록을 함께 적는다.
    """
    def grid(col: str, fmt: str) -> str:
        pivot = table.pivot(index="version", columns="age_days", values=col)
        head = "| 버전 (학습 valid AUC) | " + " | ".join(f"{c}일" for c in pivot.columns) + " |"
        lines = [head, "|---" * (len(pivot.columns) + 1) + "|"]
        for v, r in pivot.iterrows():
            base = next((m.get("valid_auc") for m in models if m["version"] == v), None)
            label = f"v{v}" + (f" ({base:.4f})" if base is not None and not pd.isna(base) else "")
            lines.append(f"| {label} | " + " | ".join("" if pd.isna(x) else format(x, fmt) for x in r) + " |")
        return "\n".join(lines)

    weak = sorted(m["version"] for m in models if not passes_min_auc(m, min_auc))
    older = table[(table["age_days"] > 0) & ~table["version"].isin(weak)].dropna(subset=["delta_auc"])
    summary = older.groupby("age_days").agg(cells=("delta_auc", "size"), mean_delta=("delta_auc", "mean"),
                                            min_delta=("delta_auc", "min"), mean_drift=("self_drift", "mean"),
                                            se=("auc_se", "mean"), rows=("rows", "sum"))
    lines = ["| 경과일 | 칸 수 | 평균 delta_auc | 가장 나쁜 delta_auc | 평균 self_drift | 칸 평균 AUC 표준오차 | 행 수 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {k}일 | {int(r.cells)} | {r.mean_delta:+.4f} | {r.min_delta:+.4f} | {r.mean_drift:+.4f} "
              f"| {r.se:.4f} | {int(r.rows):,} |" for k, r in summary.iterrows()]
    note = (f"\n\n요약에서 뺀 버전(학습 valid AUC < {min_auc}): {', '.join(f'v{v}' for v in weak)}" if weak else "")
    if candidates is not None:
        names = ", ".join(f"v{m['version']}" for m in sorted(candidates, key=lambda m: m["version"])) or "없음"
        note += f"\n\nfresh 비교 기준 후보(등록된 전체 버전 중 학습 valid AUC >= {min_auc}): {names}"
    return ("## 버전 × 경과일 AUC\n\n" + grid("auc", ".4f")
            + "\n\n## 버전 × 경과일 행 수\n\n" + grid("rows", ",.0f")
            + "\n\n## 같은 행을 그때 가장 최근 버전으로 점수 매긴 AUC 대비 차이 (delta_auc)\n\n" + grid("delta_auc", "+.4f")
            + "\n\n## 같은 버전의 경과일 0 AUC 대비 변화 (self_drift)\n\n" + grid("self_drift", "+.4f")
            + "\n\n## 경과일별 요약 (경과일 1일 이상)\n\n" + "\n".join(lines) + note + "\n")


def load_models(name: str, versions: list[int]) -> list[dict]:
    """MLflow 레지스트리에서 버전별 creation_timestamp, 학습 때 valid_auc를 읽는다. Booster는 load_booster로 따로 읽는다."""
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = MlflowClient()
    models = []
    for v in versions:
        mv = client.get_model_version(name, str(v))
        run = client.get_run(mv.run_id) if mv.run_id else None
        models.append({"version": v, "created": pd.Timestamp(mv.creation_timestamp, unit="ms", tz="UTC"),
                       "valid_auc": run.data.metrics.get("valid_auc") if run else None})
    return models


def load_booster(name: str, version: int):
    import mlflow
    import mlflow.lightgbm

    from training.train_lgbm import as_booster

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    return as_booster(mlflow.lightgbm.load_model(f"models:/{name}/{version}"))


def registered_versions(name: str) -> list[int]:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    return [int(mv.version) for mv in MlflowClient().search_model_versions(f"name='{name}'")]


def clean_dataset() -> str:
    return os.environ.get("CLEAN_BQ_DATASET", "clean")


def eval_meta(start: datetime, end: datetime, wait_hours: int, include_simulator: bool, dataset: str) -> dict:
    """평가 데이터 생성 조건. 캐시를 다시 쓸 때 이 값이 모두 같아야 한다. 시각은 UTC ISO 문자열로 맞춘다."""
    return {"start": start.astimezone(timezone.utc).isoformat(), "end": end.astimezone(timezone.utc).isoformat(),
            "label_wait_hours": int(wait_hours), "include_simulator": bool(include_simulator),
            "clean_dataset": dataset}


META_KEY = b"freshness_eval_meta"


def legacy_meta_path(eval_set: Path) -> Path:
    """예전(a365a26) 방식의 옆 메타 파일. 지금은 parquet 안에 넣고, 이 파일은 --migrate-eval-meta로만 읽는다."""
    return eval_set.with_name(eval_set.name + ".meta.json")


def read_eval_meta(eval_set: Path) -> dict | None:
    """parquet schema metadata에 든 생성 조건. 없으면 None. 데이터는 읽지 않는다."""
    import pyarrow.parquet as pq

    raw = (pq.read_schema(eval_set).metadata or {}).get(META_KEY)
    return json.loads(raw) if raw else None


def write_eval_set(df: pd.DataFrame, eval_set: Path, meta: dict) -> None:
    """생성 조건을 schema metadata로 넣은 parquet 한 파일을 임시 파일에 쓰고 os.replace로 바꾼다.

    중간에 끊기면 예전 파일(예전 데이터 + 예전 조건)이 그대로 남아, 새 데이터와 예전 조건이 섞이지 않는다.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata((table.schema.metadata or {}) | {
        META_KEY: json.dumps(meta | {"rows": len(df)}, ensure_ascii=False).encode()})
    eval_set.parent.mkdir(parents=True, exist_ok=True)
    tmp = eval_set.with_name(f".{eval_set.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, eval_set)
    finally:
        tmp.unlink(missing_ok=True)
    legacy_meta_path(eval_set).unlink(missing_ok=True)


def check_eval_meta(eval_set: Path, want: dict) -> None:
    """parquet 안 생성 조건이 want와 다르거나 없으면 멈춘다."""
    hint = "조건(--start·--end·--label-wait-hours·--include-simulator·CLEAN_BQ_DATASET)을 맞추거나 --rebuild-eval-set으로 다시 만든다"
    have = read_eval_meta(eval_set)
    if have is None:
        legacy = legacy_meta_path(eval_set)
        extra = (f" 예전 방식 메타({legacy.name})가 있으면 --migrate-eval-meta로 한 번 옮긴다." if legacy.exists() else "")
        raise SystemExit(f"{eval_set} 안에 생성 조건이 없다. {hint}.{extra}")
    diff = [f"{k}: 캐시 {have.get(k)!r} ≠ 지금 {v!r}" for k, v in want.items() if have.get(k) != v]
    if diff:
        raise SystemExit(f"{eval_set}의 생성 조건이 지금 실행과 다르다. {hint}\n  " + "\n  ".join(diff))


def migrate_legacy_meta(eval_set: Path) -> None:
    """옆 .meta.json(예전 방식)을 parquet 안으로 옮긴다. 행 수·served 범위·가상 독자 행이 메타와 맞을 때만 옮긴다."""
    legacy = legacy_meta_path(eval_set)
    if not legacy.exists():
        raise SystemExit(f"{legacy}가 없다")
    meta = json.loads(legacy.read_text())
    rows = meta.pop("rows", None)
    df = pd.read_parquet(eval_set)
    when = pd.to_datetime(df["event_timestamp"], utc=True)
    start = pd.Timestamp(meta["start"])
    stop = pd.Timestamp(meta["end"]) - pd.Timedelta(hours=meta["label_wait_hours"])
    problems = []
    if rows != len(df):
        problems.append(f"행 수 {len(df):,} ≠ 메타 {rows}")
    if len(df) and not (when.min() >= start and when.max() < stop):
        problems.append(f"served {when.min()} ~ {when.max()}가 [{start}, {stop}) 밖이다")
    if not meta["include_simulator"] and df["simulated"].astype(bool).any():
        problems.append("include_simulator=false인데 가상 독자 행이 있다")
    if problems:
        raise SystemExit(f"{legacy}가 {eval_set}와 맞지 않아 옮기지 않는다: " + "; ".join(problems))
    write_eval_set(df, eval_set, meta)
    print(f"생성 조건을 {eval_set} 안으로 옮기고 {legacy.name}를 지웠다")


def load_or_build_eval_set(eval_set: Path | None, want: dict, rebuild: bool, build) -> pd.DataFrame:
    """eval_set이 있고 조건이 같으면 다시 쓰고, 없거나 rebuild면 build()로 만들어 조건과 함께 저장한다."""
    if eval_set and eval_set.exists() and not rebuild:
        check_eval_meta(eval_set, want)
        df = pd.read_parquet(eval_set)
        print(f"평가 데이터 다시 씀: {eval_set} {len(df):,}행")
        return df
    df = build()
    if eval_set:
        write_eval_set(df, eval_set, want)
        print(f"평가 데이터 저장: {eval_set} (생성 조건은 parquet schema metadata {META_KEY.decode()})")
    return df


def build_eval_set(start: datetime, end: datetime, wait_hours: int, include_simulator: bool) -> pd.DataFrame:
    """build_training_set과 같은 쿼리·Feast join으로 평가 데이터를 만든다(valid_from=stop이라 split 열은 모두 train)."""
    project = os.environ["GCP_PROJECT_ID"]
    w = eval_window(start, end, wait_hours)
    rows = B.query_rows(project, clean_dataset(), w, include_simulator)
    entity = B.entity_frame(rows, w["valid_from"])
    print(f"impression {len(entity):,}행, 클릭 {int(entity['label'].sum()):,}, 가상 독자 "
          f"{int(entity['simulated'].sum()):,}행, {w['start']:%m-%d %H:%M} ~ {w['stop']:%m-%d %H:%M} UTC")
    if entity.empty:
        raise SystemExit("평가할 impression이 없다")
    return B.attach_features(entity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "pctr"))
    parser.add_argument("--versions", help="표에 낼 버전. 예: 1-7 또는 2,4,6. 없으면 등록된 버전 전부. "
                        "fresh 비교 기준 후보는 이 값과 상관없이 등록된 전체 버전 중 --min-auc 이상이다")
    parser.add_argument("--start", type=datetime.fromisoformat,
                        help="평가 데이터 시작(시간대 포함). 없으면 가장 오래된 버전이 만들어진 시각")
    parser.add_argument("--end", type=datetime.fromisoformat, help="평가 데이터 끝(시간대 포함). 없으면 지금")
    parser.add_argument("--label-wait-hours", type=int, default=int(os.environ.get("TRAIN_LABEL_WAIT_HOURS", "3")))
    parser.add_argument("--include-simulator", choices=["true", "false"],
                        default=os.environ.get("TRAIN_INCLUDE_SIMULATOR", "false").strip().lower(),
                        help="가상 독자 로그를 넣을지. 학습(train_include_simulator)과 같게 둔다")
    parser.add_argument("--real-only", action="store_true", help="평가 데이터에서 simulated 행을 뺀다")
    parser.add_argument("--eval-set", type=Path,
                        help="평가 데이터 parquet. 있고 안에 든 생성 조건이 같으면 다시 쓰고, 없으면 만들어 저장한다. "
                        "--start·--end가 필요하다")
    parser.add_argument("--rebuild-eval-set", action="store_true",
                        help="--eval-set 파일이 있어도 다시 만들어 덮어쓴다(생성 조건이 다를 때)")
    parser.add_argument("--migrate-eval-meta", action="store_true",
                        help="예전 방식 <eval-set>.meta.json을 parquet 안으로 한 번 옮긴다(행 수·served 범위가 맞을 때만)")
    parser.add_argument("--min-clicks", type=int, default=20, help="칸마다 AUC를 잴 최소 클릭·미클릭 수")
    parser.add_argument("--min-auc", type=float, default=0.55,
                        help="품질 하한(학습 valid AUC). 미달 버전은 fresh 후보와 요약에서 뺀다. "
                        "training/train_lgbm.py --min-auc와 같다")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models/freshness")
    args = parser.parse_args()
    if args.eval_set and not (args.start and args.end):
        # 기본값(가장 오래된 --versions 버전, 지금)은 실행마다 달라져 캐시 조건이 늘 어긋난다.
        parser.error("--eval-set을 쓰면 --start와 --end를 둘 다 준다")
    if args.migrate_eval_meta:
        if not args.eval_set:
            parser.error("--migrate-eval-meta에는 --eval-set이 필요하다")
        migrate_legacy_meta(args.eval_set)

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise SystemExit("MLFLOW_TRACKING_URI가 없다")
    available = registered_versions(args.model_name)
    versions = parse_versions(args.versions, available)
    every = {m["version"]: m for m in load_models(args.model_name, sorted(available))}
    models = [every[v] for v in versions]
    candidates = fresh_candidates(list(every.values()), args.min_auc)
    start = args.start or min(m["created"] for m in models).to_pydatetime()
    end = args.end or datetime.now(timezone.utc)
    reachable = reachable_candidates(candidates, start, eval_window(start, end, args.label_wait_hours)["stop"])
    used = {m["version"]: m for m in models + reachable}
    for m in used.values():
        m["booster"] = load_booster(args.model_name, m["version"])
    print("표에 낼 버전:", ", ".join(f"v{v}" for v in versions), "/ fresh 후보(학습 valid AUC >=",
          f"{args.min_auc}):", ", ".join(f"v{m['version']}" for m in candidates) or "없음",
          "/ 평가 구간에서 쓰는 후보:", ", ".join(f"v{m['version']}" for m in reachable) or "없음")

    include_simulator = args.include_simulator == "true"
    want = eval_meta(start, end, args.label_wait_hours, include_simulator, clean_dataset())
    df = load_or_build_eval_set(args.eval_set, want, args.rebuild_eval_set,
                                lambda: build_eval_set(start, end, args.label_wait_hours, include_simulator))
    if args.real_only:
        df = df[~df["simulated"].astype(bool)].reset_index(drop=True)
        print(f"simulated 행을 뺐다: {len(df):,}행 남음")

    table = freshness_table(df, models, predict_all(df, list(used.values())), args.min_clicks, reachable)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "freshness.csv", index=False)
    md = to_markdown(table, models, args.min_auc, candidates)
    (args.out_dir / "freshness.md").write_text(md)
    print(md)
    print(f"저장: {args.out_dir / 'freshness.csv'}, {args.out_dir / 'freshness.md'}")


if __name__ == "__main__":
    main()
