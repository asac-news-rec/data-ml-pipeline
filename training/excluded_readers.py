"""[파이프라인 구간: 학습 데이터] 학습·평가에서 뺄 시험 독자를 BigQuery `clean.excluded_readers`에 올린다.

표시(source=simulator, model_version=simulator) 없이 들어온 시험 로그를 독자 단위로 빼기 위한 표다(#67).
`training/build_training_set.py`가 이 표의 reader_id를 served에서 뺀다. 그래서 클릭 행뿐 아니라
그 독자의 노출·미클릭 행도 같이 빠진다. raw·clean·Feast 피처는 건드리지 않는다.

독자 목록 파일은 레포에 넣지 않는다(공개 레포라 독자 식별자를 올리지 않는다). 받은 파일을 그대로 넘긴다.
  - JSON: 최상위 `reader_ids`(부하 시험 exclusions*.json) 또는 `readers[].reader_id`(관심사 독자 목록)
  - CSV: `reader_id` 열이 있는 파일, 또는 한 줄에 reader_id 하나

사용:
  python training/excluded_readers.py --reason "12/1 부하 시험(infra #91)" k6-...-exclusions-v2.json ...
  python training/excluded_readers.py --dry-run --reason x files...   # BigQuery에 쓰지 않고 개수만 본다

같은 reader_id가 이미 있으면 다시 넣지 않는다(MERGE). 그래서 같은 파일을 두 번 넣어도 행이 늘지 않는다.
reason은 처음 등록값을 남긴다. 예외는 하나다: 이미 있는 독자를 `--reason "수집기 ..."`로 다시 등록하면
reason을 `수집기 ... (이전: <옛 reason>)`으로 바꾼다. 부하 시험 등으로 등록했던 독자를 나중에 수집기로 쓸 때
training/sql/ab_ctr_daily.sql이 그 독자의 노출을 첫 action 전에도 collector로 세게 하기 위해서다.
학습(build_training_set.py)은 reason을 보지 않으므로 학습 결과는 바뀌지 않는다.

환경변수:
  GCP_PROJECT_ID     BigQuery 프로젝트
  CLEAN_BQ_DATASET   기본 clean (시험은 dev_<이름>)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

READER_ID = re.compile(r"^[0-9A-Za-z][0-9A-Za-z_\-]{7,127}$")

DDL = """
CREATE TABLE IF NOT EXISTS `{table}` (
  reader_id STRING NOT NULL OPTIONS(description = '학습·평가에서 뺄 독자'),
  reason STRING NOT NULL OPTIONS(description = '왜 빼는지(시험 이름, 근거 이슈)'),
  source_file STRING OPTIONS(description = '목록을 받은 파일 이름'),
  added_at TIMESTAMP NOT NULL OPTIONS(description = '표에 넣은 시각')
)
OPTIONS(description = '표시 없이 들어온 시험 독자. build_training_set.py가 학습·평가에서 뺀다(data-ml-pipeline #67)')
"""

MERGE = """
MERGE `{table}` AS t
USING (
  SELECT reader_id, ANY_VALUE(source_file) AS source_file
  FROM UNNEST(@rows) GROUP BY reader_id
) AS n
ON t.reader_id = n.reader_id
WHEN MATCHED AND STARTS_WITH(@reason, '수집기') AND NOT STARTS_WITH(t.reason, '수집기') THEN
  UPDATE SET reason = CONCAT(@reason, ' (이전: ', t.reason, ')')
WHEN NOT MATCHED THEN
  INSERT (reader_id, reason, source_file, added_at)
  VALUES (n.reader_id, @reason, n.source_file, CURRENT_TIMESTAMP())
"""


def read_ids(path: Path) -> list[str]:
    """파일 하나에서 reader_id를 꺼낸다. 형식이 맞지 않는 값이 있으면 멈춘다."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        if "reader_ids" in data:
            ids = data["reader_ids"]
            if not isinstance(ids, list):
                raise ValueError(f"{path.name}: reader_ids가 배열이 아니다")
        elif "readers" in data:
            ids = [r["reader_id"] for r in data["readers"]]
        else:
            raise ValueError(f"{path.name}: reader_ids나 readers가 없다")
    else:
        rows = [r for r in csv.reader(text.splitlines()) if r and r[0].strip()]
        if rows and rows[0][0].strip() == "reader_id":
            rows = rows[1:]
        ids = [r[0].strip() for r in rows]
    bad = [i for i in ids if not isinstance(i, str) or not READER_ID.match(i)]
    if bad:
        raise ValueError(f"{path.name}: reader_id 형식이 아니다: {bad[:3]}")
    return ids


def collect(paths: list[Path]) -> list[tuple[str, str]]:
    """(reader_id, source_file). 여러 파일에 같은 독자가 있으면 처음 파일 하나만 남긴다."""
    seen: dict[str, str] = {}
    for p in paths:
        for rid in read_ids(p):
            seen.setdefault(rid, p.name)
    return sorted(seen.items())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--reason", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if not args.reason.strip():
        sys.exit("--reason이 비어 있다")
    rows = collect(args.files)
    print(f"파일 {len(args.files)}개, reader_id {len(rows):,}명")
    if not rows:
        # 실패한 시험의 제외 파일은 reader_ids가 빈 배열일 수 있다. 빈 STRUCT 배열은 BigQuery가
        # 필드 타입을 몰라 거부하므로, 표를 건드리기 전에 끝낸다.
        print("넣을 reader_id가 없다. BigQuery에 쓰지 않는다.")
        return
    if args.dry_run:
        return
    if not os.environ.get("GCP_PROJECT_ID"):
        sys.exit("환경변수가 없다: GCP_PROJECT_ID")
    from google.cloud import bigquery

    project = os.environ["GCP_PROJECT_ID"]
    table = f"{project}.{os.environ.get('CLEAN_BQ_DATASET', 'clean')}.excluded_readers"
    client = bigquery.Client(project=project)
    client.query(DDL.format(table=table)).result()
    param = bigquery.ArrayQueryParameter("rows", "STRUCT", [
        bigquery.StructQueryParameter(None, bigquery.ScalarQueryParameter("reader_id", "STRING", rid),
                                      bigquery.ScalarQueryParameter("source_file", "STRING", src))
        for rid, src in rows])
    job = client.query(MERGE.format(table=table), job_config=bigquery.QueryJobConfig(
        query_parameters=[param, bigquery.ScalarQueryParameter("reason", "STRING", args.reason)]))
    job.result()
    n = job.num_dml_affected_rows or 0
    if args.reason.startswith("수집기"):
        print(f"{table}: 새로 넣거나 reason을 수집기로 바꾼 독자 {n:,}명")
    else:
        print(f"{table}: 새로 넣은 독자 {n:,}명")


if __name__ == "__main__":
    main()
