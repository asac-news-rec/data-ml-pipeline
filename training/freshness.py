"""[파이프라인 구간: 모델 평가] 모델 신선도 벤치마크. 등록된 pctr 버전을 학습 뒤 날짜의 로그로 다시 평가한다.

목적: champion 교체 기준 --champion-max-age-days(training/train_lgbm.py, 임시값 7일)를 정할 근거를 만든다.
"모델이 만들어지고 며칠 지나면 AUC가 얼마나 떨어지는가"를 버전 × 경과일 표로 낸다.

평가 데이터는 training/build_training_set.py와 같은 쿼리(label, 시험 독자·수집기 독자 제외,
TRAIN_INCLUDE_SIMULATOR)와 같은 Feast point-in-time join으로 만든다. 입력 행렬은 serving/matrix.py를 쓴다.

경과일: impression served_at - 모델 버전 creation_timestamp를 24시간 단위로 내림한 값이다.
training/train_lgbm.py가 champion 나이(age_days)를 재는 방법과 같다. 0 = 만들어진 뒤 첫 24시간.
같은 행에서 그때 가장 최근 버전(fresh)의 AUC도 같이 재서 차이(delta_auc)를 낸다. 날마다 데이터가 달라
AUC 절대값이 흔들리므로, 같은 행끼리 비교한 delta_auc를 기준으로 본다.

실행 (MLflow는 bastion 포트포워딩 등으로 열어 둔다):
  GCP_PROJECT_ID=final-project-513508 FEAST_REGISTRY_PATH=gs://.../feast/registry.pb \\
  FEAST_BQ_TEMP_DATASET=dev_yoonmo MLFLOW_TRACKING_URI=http://localhost:5000 \\
  python training/freshness.py --versions 1-7 --eval-set /tmp/eval.parquet --out-dir /tmp/freshness

결과: <out-dir>/freshness.csv (버전·경과일별 한 행), <out-dir>/freshness.md (표)
"""
from __future__ import annotations

import argparse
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


def fresh_predictions(when: pd.Series, models: list[dict], preds: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """행마다 그 served 시각에 가장 최근이던 버전(created <= served_at)의 예측과 그 버전 번호.

    매일 재학습해서 늘 최신 버전을 쓰는 경우의 예측이다. 그때 있던 버전이 없으면 NaN·0이다.
    """
    p, which = np.full(len(when), np.nan), np.zeros(len(when), dtype=int)
    for m in sorted(models, key=lambda m: m["created"]):
        later = (when >= m["created"]).to_numpy()
        p[later], which[later] = preds[m["version"]][later], m["version"]
    return p, which


def freshness_table(df: pd.DataFrame, models: list[dict], preds: dict[int, np.ndarray],
                    min_clicks: int = 20) -> pd.DataFrame:
    """버전 × 경과일 표(긴 형식). models: [{"version", "created"(UTC Timestamp), ...}].

    같은 칸의 행을 행마다 그때 가장 최근 버전(fresh)으로 점수 매긴 AUC도 재서 delta_auc = auc - fresh_auc를 낸다.
    경과일 0인 칸은 대부분 자기 자신이 fresh라 delta_auc가 0에 가깝다.
    """
    when = pd.to_datetime(df["event_timestamp"], utc=True)
    y = df["label"].to_numpy(int)
    fresh_p, fresh_v = fresh_predictions(when, models, preds)
    rows = []
    for m in models:
        age = (when - m["created"]).dt.total_seconds() // 86400
        for k in sorted(int(a) for a in pd.unique(age[age >= 0])):
            mask = (age == k).to_numpy()
            begin = m["created"] + pd.Timedelta(days=k)
            row = {"version": m["version"], "age_days": k, "from_kst": begin.tz_convert(KST).strftime("%m-%d %H:%M"),
                   "fresh_versions": "/".join(f"v{v}" for v in sorted(set(fresh_v[mask])))}
            row |= _metrics(y[mask], preds[m["version"]][mask], min_clicks)
            row["fresh_auc"] = _metrics(y[mask], fresh_p[mask], min_clicks)["auc"]
            row["delta_auc"] = row["auc"] - row["fresh_auc"]
            rows.append(row)
    table = pd.DataFrame(rows)
    if not table.empty:
        # 같은 버전의 경과일 0 AUC 대비 변화. 날마다 데이터가 달라 흔들리지만 모델 품질 차이는 섞이지 않는다.
        first = table[table["age_days"] == 0].set_index("version")["auc"]
        table["self_drift"] = table["auc"] - table["version"].map(first)
    return table


def to_markdown(table: pd.DataFrame, models: list[dict], min_auc: float = 0.55) -> str:
    """버전 × 경과일 AUC·행 수·delta_auc·self_drift 표와 경과일별 요약.

    요약에서는 학습 때 valid AUC가 min_auc(training/train_lgbm.py --min-auc) 미만이라 champion이 될 수 없던
    버전을 뺀다.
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

    weak = sorted(m["version"] for m in models if m.get("valid_auc") is not None and m["valid_auc"] < min_auc)
    older = table[(table["age_days"] > 0) & ~table["version"].isin(weak)].dropna(subset=["delta_auc"])
    summary = older.groupby("age_days").agg(cells=("delta_auc", "size"), mean_delta=("delta_auc", "mean"),
                                            min_delta=("delta_auc", "min"), mean_drift=("self_drift", "mean"),
                                            se=("auc_se", "mean"), rows=("rows", "sum"))
    lines = ["| 경과일 | 칸 수 | 평균 delta_auc | 가장 나쁜 delta_auc | 평균 self_drift | 칸 평균 AUC 표준오차 | 행 수 |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {k}일 | {int(r.cells)} | {r.mean_delta:+.4f} | {r.min_delta:+.4f} | {r.mean_drift:+.4f} "
              f"| {r.se:.4f} | {int(r.rows):,} |" for k, r in summary.iterrows()]
    note = (f"\n\n요약에서 뺀 버전(학습 valid AUC < {min_auc}): {', '.join(f'v{v}' for v in weak)}" if weak else "")
    return ("## 버전 × 경과일 AUC\n\n" + grid("auc", ".4f")
            + "\n\n## 버전 × 경과일 행 수\n\n" + grid("rows", ",.0f")
            + "\n\n## 같은 행을 그때 가장 최근 버전으로 점수 매긴 AUC 대비 차이 (delta_auc)\n\n" + grid("delta_auc", "+.4f")
            + "\n\n## 같은 버전의 경과일 0 AUC 대비 변화 (self_drift)\n\n" + grid("self_drift", "+.4f")
            + "\n\n## 경과일별 요약 (경과일 1일 이상)\n\n" + "\n".join(lines) + note + "\n")


def load_models(name: str, versions: list[int]) -> list[dict]:
    """MLflow 레지스트리에서 버전별 Booster, creation_timestamp, 학습 때 valid_auc를 읽는다."""
    import mlflow
    import mlflow.lightgbm
    from mlflow import MlflowClient

    from training.train_lgbm import as_booster

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    client = MlflowClient()
    models = []
    for v in versions:
        mv = client.get_model_version(name, str(v))
        run = client.get_run(mv.run_id) if mv.run_id else None
        models.append({"version": v, "created": pd.Timestamp(mv.creation_timestamp, unit="ms", tz="UTC"),
                       "valid_auc": run.data.metrics.get("valid_auc") if run else None,
                       "booster": as_booster(mlflow.lightgbm.load_model(f"models:/{name}/{v}"))})
    return models


def registered_versions(name: str) -> list[int]:
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    return [int(mv.version) for mv in MlflowClient().search_model_versions(f"name='{name}'")]


def build_eval_set(start: datetime, end: datetime, wait_hours: int, include_simulator: bool) -> pd.DataFrame:
    """build_training_set과 같은 쿼리·Feast join으로 평가 데이터를 만든다(split 열은 모두 valid)."""
    project = os.environ["GCP_PROJECT_ID"]
    w = eval_window(start, end, wait_hours)
    rows = B.query_rows(project, os.environ.get("CLEAN_BQ_DATASET", "clean"), w, include_simulator)
    entity = B.entity_frame(rows, w["valid_from"])
    print(f"impression {len(entity):,}행, 클릭 {int(entity['label'].sum()):,}, 가상 독자 "
          f"{int(entity['simulated'].sum()):,}행, {w['start']:%m-%d %H:%M} ~ {w['stop']:%m-%d %H:%M} UTC")
    if entity.empty:
        raise SystemExit("평가할 impression이 없다")
    return B.attach_features(entity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-name", default=os.environ.get("MODEL_NAME", "pctr"))
    parser.add_argument("--versions", help="예: 1-7 또는 2,4,6. 없으면 등록된 버전 전부")
    parser.add_argument("--start", type=datetime.fromisoformat,
                        help="평가 데이터 시작(시간대 포함). 없으면 가장 오래된 버전이 만들어진 시각")
    parser.add_argument("--end", type=datetime.fromisoformat, help="평가 데이터 끝(시간대 포함). 없으면 지금")
    parser.add_argument("--label-wait-hours", type=int, default=int(os.environ.get("TRAIN_LABEL_WAIT_HOURS", "3")))
    parser.add_argument("--include-simulator", choices=["true", "false"],
                        default=os.environ.get("TRAIN_INCLUDE_SIMULATOR", "false").strip().lower(),
                        help="가상 독자 로그를 넣을지. 학습(train_include_simulator)과 같게 둔다")
    parser.add_argument("--real-only", action="store_true", help="평가 데이터에서 simulated 행을 뺀다")
    parser.add_argument("--eval-set", type=Path, help="평가 데이터 parquet. 있으면 다시 쓰고, 없으면 만들어 저장한다")
    parser.add_argument("--min-clicks", type=int, default=20, help="칸마다 AUC를 잴 최소 클릭·미클릭 수")
    parser.add_argument("--min-auc", type=float, default=0.55,
                        help="요약에서 뺄 버전 기준(학습 valid AUC). training/train_lgbm.py --min-auc와 같다")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "models/freshness")
    args = parser.parse_args()

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise SystemExit("MLFLOW_TRACKING_URI가 없다")
    versions = parse_versions(args.versions, registered_versions(args.model_name))
    models = load_models(args.model_name, versions)
    start = args.start or min(m["created"] for m in models).to_pydatetime()
    end = args.end or datetime.now(timezone.utc)

    if args.eval_set and args.eval_set.exists():
        df = pd.read_parquet(args.eval_set)
        print(f"평가 데이터 다시 씀: {args.eval_set} {len(df):,}행")
    else:
        df = build_eval_set(start, end, args.label_wait_hours, args.include_simulator == "true")
        if args.eval_set:
            args.eval_set.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(args.eval_set, index=False)
            print(f"평가 데이터 저장: {args.eval_set}")
    if args.real_only:
        df = df[~df["simulated"].astype(bool)].reset_index(drop=True)
        print(f"simulated 행을 뺐다: {len(df):,}행 남음")

    table = freshness_table(df, models, predict_all(df, models), args.min_clicks)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out_dir / "freshness.csv", index=False)
    md = to_markdown(table, models, args.min_auc)
    (args.out_dir / "freshness.md").write_text(md)
    print(md)
    print(f"저장: {args.out_dir / 'freshness.csv'}, {args.out_dir / 'freshness.md'}")


if __name__ == "__main__":
    main()
