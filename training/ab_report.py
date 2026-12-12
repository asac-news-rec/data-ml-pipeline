"""[파이프라인 구간: 학습·평가] 모델 버전별 하루 CTR 표를 BigQuery에서 뽑는다(온라인 A/B 비교).

`training/sql/ab_ctr_daily.sql` 하나를 실행한다. 노출·클릭·제외 기준은 `training/build_training_set.py`와 같다.
결과 열: date(KST), segment(real·collector), arm, in_experiment, model_version, impressions, clicks, ctr, readers.
arm은 `serving/ab.yaml`의 salt·비율로 추론 서버(serving/ab.py bucket())와 같은 식으로 BigQuery에서 다시 계산한다.

사용:
  python training/ab_report.py                       # 오늘(KST)까지 최근 7일
  python training/ab_report.py --days 14 --end-date 2026-12-08
  python training/ab_report.py --dry-run             # 실행하지 않고 읽을 바이트만 본다
  python training/ab_report.py --print-sql --looker  # Looker Studio 맞춤 쿼리로 붙여 넣을 SQL

마지막 날(특히 오늘)은 클릭이 아직 다 도착하지 않아 CTR이 낮게 나올 수 있다. 클릭은 @last_date 다음 날까지 본다.

환경변수:
  GCP_PROJECT_ID     BigQuery 프로젝트
  CLEAN_BQ_DATASET   기본 clean (시험은 dev_<이름>)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

KST = timezone(timedelta(hours=9))
SQL = Path(__file__).parent / "sql" / "ab_ctr_daily.sql"
AB_CONFIG = Path(__file__).resolve().parents[1] / "serving" / "ab.yaml"
TABLES = ("served", "actions", "excluded_readers")
COLUMNS = ("date", "segment", "arm", "in_experiment", "model_version", "impressions", "clicks", "ctr", "readers")
# salt·arm·model 이름은 SQL 문자열 리터럴로 들어간다. 따옴표·역슬래시가 섞이지 않게 글자를 제한한다.
SAFE_NAME = re.compile(r"[A-Za-z0-9_.:-]+")
# Looker Studio 맞춤 쿼리의 날짜 범위 매개변수(@DS_START_DATE, @DS_END_DATE, YYYYMMDD 문자열)로 바꾼다.
LOOKER_PARAMS = {
    "@action_last_date": "DATE_ADD(PARSE_DATE('%Y%m%d', @DS_END_DATE), INTERVAL 1 DAY)",
    "@first_date": "PARSE_DATE('%Y%m%d', @DS_START_DATE)",
    "@last_date": "PARSE_DATE('%Y%m%d', @DS_END_DATE)",
}


def dates(end: date, days: int) -> dict:
    """served_date [first_date, last_date]와 클릭을 볼 마지막 event_date(last_date 다음 날)."""
    if days < 1:
        raise ValueError("--days는 1 이상이어야 한다")
    return {"first_date": end - timedelta(days=days - 1), "last_date": end,
            "action_last_date": end + timedelta(days=1)}


def load_ab(path: Path = AB_CONFIG) -> dict:
    """serving/ab.yaml에서 salt와 arm별 bucket 범위 [lo, hi)를 읽는다. 추론 서버 Router와 같이 위 arm부터 percent만큼 차지한다."""
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    salt, arms, lo = str(raw.get("salt") or ""), [], 0
    for a in raw.get("arms") or []:
        name, model, percent = str(a.get("name") or ""), str(a.get("model") or ""), a.get("percent")
        if type(percent) is not int or percent < 0:
            raise ValueError("ab.yaml percent는 0 이상의 정수여야 한다")
        arms.append({"name": name, "model": model, "lo": lo, "hi": lo + percent})
        lo += percent
    if not arms or lo != 100:
        raise ValueError(f"ab.yaml arms percent 합이 {lo}이다. 100이어야 한다")
    for value in [salt] + [a["name"] for a in arms] + [a["model"] for a in arms]:
        if not SAFE_NAME.fullmatch(value):
            raise ValueError(f"ab.yaml 값 {value!r}에 SQL 리터럴로 쓸 수 없는 글자가 있다")
    return {"salt": salt, "arms": arms}


def arms_sql(ab: dict) -> str:
    return "\n  UNION ALL ".join(f"SELECT '{a['name']}' AS arm, '{a['model']}' AS model, {a['lo']} AS lo, {a['hi']} AS hi" for a in ab["arms"])


def render(project: str, clean: str, looker: bool = False, ab: dict | None = None) -> str:
    ab = ab or load_ab()
    text = SQL.read_text(encoding="utf-8")
    text = text.replace("{ab_arms}", arms_sql(ab)).replace("{ab_salt}", f"'{ab['salt']}'")
    for t in TABLES:   # format()은 주석의 중괄호도 건드리므로 정한 이름만 바꾼다
        text = text.replace(f"`{{clean_{t}}}`", f"`{project}.{clean}.{t}`")
    if looker:
        for name, expr in LOOKER_PARAMS.items():   # 어느 이름도 다른 이름의 부분 문자열이 아니라 순서는 무관하다
            text = text.replace(name, expr)
    return text


def params(values: dict) -> list:
    from google.cloud import bigquery

    return [bigquery.ScalarQueryParameter(k, "DATE", values[k]) for k in ("first_date", "last_date", "action_last_date")]


def table(rows: list[dict]) -> str:
    """결과를 markdown 표로 만든다."""
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for r in rows:
        ctr = "" if r["ctr"] is None else f"{r['ctr']:.2%}"
        flag = "NULL" if r["in_experiment"] is None else str(bool(r["in_experiment"])).lower()
        lines.append(f"| {r['date']} | {r['segment']} | {r['arm'] or 'NULL'} | {flag} | {r['model_version'] or 'NULL'} "
                     f"| {r['impressions']:,} | {r['clicks']:,} | {ctr} | {r['readers']:,} |")
    return "\n".join(lines)


def out_of_experiment(rows: list[dict]) -> list[dict]:
    """in_experiment=FALSE 행. arm의 모델과 점수를 낸 모델이 다르다(SQL 주석 (1)~(3)). A/B 판정에서 뺀다."""
    return [r for r in rows if r["in_experiment"] is not None and not r["in_experiment"]]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--end-date", type=date.fromisoformat, default=None, help="마지막 served_date(KST). 기본 오늘")
    ap.add_argument("--dry-run", action="store_true", help="실행하지 않고 읽을 바이트만 출력한다")
    ap.add_argument("--print-sql", action="store_true", help="표 경로를 채운 SQL만 출력한다")
    ap.add_argument("--looker", action="store_true", help="--print-sql에서 Looker Studio 날짜 매개변수를 쓴다")
    ap.add_argument("--ab-config", type=Path, default=AB_CONFIG,
                    help="arm을 다시 계산할 ab.yaml. 기본은 지금 serving/ab.yaml. salt가 다른 과거 실험 기간은 그때 파일을 준다")
    args = ap.parse_args(argv)
    if not os.environ.get("GCP_PROJECT_ID"):
        sys.exit("환경변수가 없다: GCP_PROJECT_ID")
    project = os.environ["GCP_PROJECT_ID"]
    clean = os.environ.get("CLEAN_BQ_DATASET", "clean")
    if args.print_sql:
        print(render(project, clean, looker=args.looker, ab=load_ab(args.ab_config)))
        return
    values = dates(args.end_date or datetime.now(KST).date(), args.days)
    ab = load_ab(args.ab_config)
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    config = bigquery.QueryJobConfig(query_parameters=params(values), dry_run=args.dry_run, use_query_cache=False)
    job = client.query(render(project, clean, ab=ab), job_config=config)
    print(f"served_date {values['first_date']} ~ {values['last_date']}, 클릭은 event_date {values['action_last_date']}까지")
    if args.dry_run:
        print(f"dry run: {job.total_bytes_processed:,} bytes ({job.total_bytes_processed / 2**20:.1f} MiB)")
        return
    rows = [dict(r.items()) for r in job.result()]
    print(table(rows))
    off = out_of_experiment(rows)
    if off:
        days = sorted({str(r["date"]) for r in off})
        print(f"⚠️ in_experiment=false 노출 {sum(r['impressions'] for r in off):,}건({', '.join(days)}): arm의 모델과 점수를 낸 모델이 다르다. "
              f"실험이 꺼졌던 시간, MODEL_URI 고정, 또는 ab.yaml salt({ab['salt']})와 다른 실험 기간이다. A/B 판정에서 뺀다.")
    print(f"읽은 바이트: {job.total_bytes_processed:,} ({job.total_bytes_processed / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
