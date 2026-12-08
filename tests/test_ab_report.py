"""모델 버전별 하루 CTR: 날짜 범위, SQL 렌더링, 학습과 같은 제외 기준."""
import re
import sqlite3
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import ab_report as A


class Dates(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(A.dates(date(2026, 12, 8), 7), {
            "first_date": date(2026, 12, 2), "last_date": date(2026, 12, 8), "action_last_date": date(2026, 12, 9)})
        self.assertEqual(A.dates(date(2026, 12, 8), 1)["first_date"], date(2026, 12, 8))

    def test_bad_days(self):
        with self.assertRaises(ValueError):
            A.dates(date(2026, 12, 8), 0)


class Render(unittest.TestCase):
    def test_tables_filled(self):
        sql = A.render("p", "clean")
        for t in ("served", "actions", "excluded_readers"):
            self.assertIn(f"`p.clean.{t}`", sql)
        self.assertNotIn("{clean_", sql)
        self.assertNotIn("SELECT *", sql)

    def test_partition_filters(self):
        sql = A.render("p", "clean")
        self.assertIn("s.served_date BETWEEN @first_date AND @last_date", sql)
        self.assertIn("event_date BETWEEN @first_date AND @action_last_date", sql)
        self.assertIn("event_date <= @action_last_date", sql)

    def test_looker_params(self):
        sql = A.render("p", "clean", looker=True)
        self.assertNotRegex(sql, r"@(first_date|last_date|action_last_date)\b")
        self.assertIn("s.served_date BETWEEN PARSE_DATE('%Y%m%d', @DS_START_DATE) "
                      "AND PARSE_DATE('%Y%m%d', @DS_END_DATE)", sql)
        self.assertIn("DATE_ADD(PARSE_DATE('%Y%m%d', @DS_END_DATE), INTERVAL 1 DAY)", sql)

    def test_table(self):
        out = A.table([{"date": date(2026, 12, 8), "segment": "real", "model_version": None, "impressions": 1000, "clicks": 3,
                        "ctr": 0.003, "readers": 2}])
        self.assertIn("| 2026-12-08 | real | NULL | 1,000 | 3 | 0.30% | 2 |", out)


class CountIf:
    def __init__(self):
        self.n = 0

    def step(self, x):
        self.n += 1 if x else 0

    def finalize(self):
        return self.n


def run_query(served, actions, excluded):
    """A.render() SQL을 SQLite로 돌린다. 백틱과 @매개변수만 바꾸고 조건은 그대로 쓴다."""
    q = A.render("p", "clean").replace("`p.clean.", "").replace("`", "")
    q = re.sub(r"@(\w+)", r":\1", q)
    db = sqlite3.connect(":memory:")
    db.create_function("SAFE_DIVIDE", 2, lambda a, b: None if not b else a / b)
    db.create_aggregate("COUNTIF", 1, CountIf)
    db.execute("CREATE TABLE served (impression_id, reader_id, served_date, model_version)")
    db.execute("CREATE TABLE actions (impression_id, reader_id, event_type, event_date, source)")
    db.execute("CREATE TABLE excluded_readers (reader_id)")
    db.executemany("INSERT INTO served VALUES (?, ?, ?, ?)", served)
    db.executemany("INSERT INTO actions VALUES (?, ?, ?, ?, ?)", actions)
    db.executemany("INSERT INTO excluded_readers VALUES (?)", [(r,) for r in excluded])
    params = {k: v.isoformat() for k, v in A.dates(date(2026, 12, 8), 2).items()}
    return [tuple(r) for r in db.execute(q, params)]


class Aggregate(unittest.TestCase):
    D7, D8, D9 = "2026-12-07", "2026-12-08", "2026-12-09"

    def test_ctr_by_day_and_model(self):
        served = [("i1", "r1", self.D7, "pctr@6"), ("i2", "r2", self.D7, "pctr@6"),
                  ("i3", "r1", self.D8, "pctr@7"), ("i4", "r1", self.D8, "pctr@7"), ("i5", "r3", self.D8, None)]
        actions = [("i1", "r1", "article_open", self.D7, "browser"),
                   ("i1", "r1", "article_open", self.D7, "browser"),   # 같은 노출의 두 번째 클릭은 1번으로 센다
                   ("i3", "r1", "article_open", self.D9, "browser"),   # 다음 날 도착한 클릭도 센다
                   ("i4", "r1", "dwell", self.D8, "browser")]          # article_open이 아니면 클릭이 아니다
        self.assertEqual(run_query(served, actions, []), [
            (self.D7, "real", "pctr@6", 2, 1, 0.5, 2), (self.D8, "real", None, 1, 0, 0.0, 1),
            (self.D8, "real", "pctr@7", 2, 1, 0.5, 1)])

    def test_out_of_range_rows_ignored(self):
        served = [("i1", "r1", "2026-12-06", "pctr@6"), ("i2", "r1", self.D8, "pctr@7")]
        actions = [("i2", "r1", "article_open", "2026-12-10", "browser")]   # action_last_date(12/9) 뒤
        self.assertEqual(run_query(served, actions, []), [(self.D8, "real", "pctr@7", 1, 0, 0.0, 1)])

    def test_exclusions_and_collector_segment(self):
        # 시험 독자·가상 독자는 빼고, 수집기 독자는 collector로 따로 센다
        served = [("i1", "real", self.D8, "pctr@7"), ("i2", "test", self.D8, "pctr@7"),
                  ("i3", "col", self.D8, "pctr@7"), ("i4", "sim", self.D8, "simulator"), ("i5", None, self.D8, "pctr@7")]
        actions = [("i3", "col", "article_open", self.D8, "simulator"), ("i4", "sim", "article_open", self.D8, "simulator"),
                   ("x", None, "article_open", self.D8, "simulator")]
        self.assertEqual(run_query(served, actions, ["test", None]), [
            (self.D8, "collector", "pctr@7", 1, 1, 1.0, 1), (self.D8, "real", "pctr@7", 2, 0, 0.0, 1)])


if __name__ == "__main__":
    unittest.main()
