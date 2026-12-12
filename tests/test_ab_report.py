"""모델 버전별 하루 CTR: 날짜 범위, SQL 렌더링, 학습과 같은 제외 기준, A/B arm 재계산."""
import hashlib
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
        out = A.table([{"date": date(2026, 12, 8), "segment": "real", "arm": None, "in_experiment": None, "model_version": None, "impressions": 1000,
                        "clicks": 3, "ctr": 0.003, "readers": 2}])
        self.assertIn("| 2026-12-08 | real | NULL | NULL | NULL | 1,000 | 3 | 0.30% | 2 |", out)

    def test_ab_filled_from_yaml(self):
        # 운영 serving/ab.yaml 값(salt, control 50 · treatment 50)이 SQL에 들어간다
        sql = A.render("p", "clean")
        self.assertNotIn("{ab_", sql)
        self.assertIn("SHA256(CONCAT('pctr-ab-002', ':', reader_id))", sql)
        self.assertIn("SELECT 'control' AS arm, 'pctr' AS model, 0 AS lo, 50 AS hi\n"
                      "  UNION ALL SELECT 'treatment' AS arm, 'pctr_xgb' AS model, 50 AS lo, 100 AS hi", sql)


class LoadAb(unittest.TestCase):
    def write(self, text):
        import tempfile
        f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8")
        f.write(text)
        f.close()
        return Path(f.name)

    def test_bounds_in_order(self):
        ab = A.load_ab(self.write("salt: s\narms:\n  - {name: a, model: pctr, percent: 30}\n  - {name: b, model: pctr_xgb, percent: 70}\n"))
        self.assertEqual(ab, {"salt": "s", "arms": [{"name": "a", "model": "pctr", "lo": 0, "hi": 30},
                                                    {"name": "b", "model": "pctr_xgb", "lo": 30, "hi": 100}]})

    def test_rejects_bad_config(self):
        for text in ("salt: s\narms:\n  - {name: a, model: m, percent: 60}\n",                  # 합이 100이 아니다
                     "salt: s\narms:\n  - {name: a, model: m, percent: true}\n",                # bool
                     "salt: \"x'; DROP\"\narms:\n  - {name: a, model: m, percent: 100}\n"):    # SQL 리터럴을 깨는 글자
            with self.assertRaises(ValueError):
                A.load_ab(self.write(text))


class CountIf:
    def __init__(self):
        self.n = 0

    def step(self, x):
        self.n += 1 if x else 0

    def finalize(self):
        return self.n


class LogicalOr:
    def __init__(self):
        self.v = False

    def step(self, x):
        self.v = self.v or bool(x)

    def finalize(self):
        return self.v


# 기존 집계 테스트용: arm 하나가 bucket 전체를 차지한다(모델 행은 모두 arm 'a')
ONE_ARM = {"salt": "t", "arms": [{"name": "a", "model": "pctr", "lo": 0, "hi": 100}]}
AB = {"salt": "pctr-ab-002", "arms": [{"name": "control", "model": "pctr", "lo": 0, "hi": 50},
                                      {"name": "treatment", "model": "pctr_xgb", "lo": 50, "hi": 100}]}


def py_bucket(salt, reader_id):
    """serving/ab.py bucket()과 같은 식(서빙 모듈은 mlflow를 읽어 여기서 import하지 않는다)."""
    return int.from_bytes(hashlib.sha256(f"{salt}:{reader_id}".encode()).digest()[:8], "big") % 100


def run_query(served, actions, excluded, ab=ONE_ARM):
    """A.render() SQL을 SQLite로 돌린다. 백틱과 @매개변수만 바꾸고 조건은 그대로 쓴다.

    BigQuery의 CAST('0x…' AS INT64)는 SQLite에 없어 HEXINT()로 바꾼다. 나머지 bucket 식(SHA256·SUBSTR·MOD)은 그대로 돈다.
    excluded 항목은 reader_id 하나(reason='부하 시험') 또는 (reader_id, reason)이다.
    """
    q = A.render("p", "clean", ab=ab).replace("`p.clean.", "").replace("`", "")
    q, n = re.subn(r"CAST\(CONCAT\('0x', (TO_HEX\(SUBSTR\(digest, \d, 4\)\))\) AS INT64\)", r"HEXINT(\1)", q)
    assert n == 2, "bucket 식이 바뀌었다. 이 치환과 BigQuery 운영 대조를 다시 확인한다"
    q = re.sub(r"@(\w+)", r":\1", q)
    db = sqlite3.connect(":memory:")
    db.create_function("SHA256", 1, lambda s: hashlib.sha256(s.encode()).digest())
    db.create_function("CONCAT", -1, lambda *a: None if None in a else "".join(a))
    db.create_function("TO_HEX", 1, lambda b: b.hex())
    db.create_function("HEXINT", 1, lambda h: int(h, 16))
    db.create_function("MOD", 2, lambda a, b: a % b)
    db.create_function("REGEXP_EXTRACT", 2, lambda v, pat: None if v is None or not re.search(pat, v)
                       else re.search(pat, v).group(1))
    db.create_function("SAFE_DIVIDE", 2, lambda a, b: None if not b else a / b)
    # SQLite 내장 IF()는 3.48부터다. Ubuntu 24.04 기본(3.45)·3.46에서도 돌도록 직접 등록한다.
    db.create_function("IF", 3, lambda c, a, b: a if c else b)
    db.create_aggregate("COUNTIF", 1, CountIf)
    db.create_aggregate("LOGICAL_OR", 1, LogicalOr)
    db.create_function("STARTS_WITH", 2, lambda s, p: None if s is None else s.startswith(p))
    db.execute("CREATE TABLE served (impression_id, reader_id, served_date, model_version)")
    db.execute("CREATE TABLE actions (impression_id, reader_id, event_type, event_date, source)")
    db.execute("CREATE TABLE excluded_readers (reader_id, reason)")
    db.executemany("INSERT INTO served VALUES (?, ?, ?, ?)", served)
    db.executemany("INSERT INTO actions VALUES (?, ?, ?, ?, ?)", actions)
    db.executemany("INSERT INTO excluded_readers VALUES (?, ?)",
                   [r if isinstance(r, tuple) else (r, "부하 시험") for r in excluded])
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
            (self.D7, "real", "a", True, "pctr@6", 2, 1, 0.5, 2), (self.D8, "real", None, None, None, 1, 0, 0.0, 1),
            (self.D8, "real", "a", True, "pctr@7", 2, 1, 0.5, 1)])

    def test_out_of_range_rows_ignored(self):
        served = [("i1", "r1", "2026-12-06", "pctr@6"), ("i2", "r1", self.D8, "pctr@7")]
        actions = [("i2", "r1", "article_open", "2026-12-10", "browser")]   # action_last_date(12/9) 뒤
        self.assertEqual(run_query(served, actions, []), [(self.D8, "real", "a", True, "pctr@7", 1, 0, 0.0, 1)])

    def test_exclusions_and_collector_segment(self):
        # 시험 독자·가상 독자는 빼고, 수집기 독자는 collector로 따로 센다
        served = [("i1", "real", self.D8, "pctr@7"), ("i2", "test", self.D8, "pctr@7"),
                  ("i3", "col", self.D8, "pctr@7"), ("i4", "sim", self.D8, "simulator"), ("i5", None, self.D8, "pctr@7")]
        actions = [("i3", "col", "article_open", self.D8, "simulator"), ("i4", "sim", "article_open", self.D8, "simulator"),
                   ("x", None, "article_open", self.D8, "simulator")]
        # reader_id가 없는 노출(i5)은 arm을 다시 계산할 수 없어 arm NULL 행으로 따로 센다
        self.assertEqual(run_query(served, actions, ["test", None]), [
            (self.D8, "collector", "a", True, "pctr@7", 1, 1, 1.0, 1), (self.D8, "real", None, None, "pctr@7", 1, 0, 0.0, 0),
            (self.D8, "real", "a", True, "pctr@7", 1, 0, 0.0, 1)])

    def test_registered_collector_stays_collector(self):
        # README 절차대로 수집 전에 excluded_readers에 등록한 수집기 독자도 collector로 센다.
        #   col: 등록됐고 source='simulator' action이 있다(reason은 수집기 표시가 없는 옛 등록)
        #   pre: reason이 '수집기'로 시작하고 action이 아직 없다(노출만 받음)
        #   load: 부하 시험으로 등록, 수집기 아님 → 뺀다
        served = [("i1", "real", self.D8, "pctr@7"), ("i2", "col", self.D8, "pctr@7"), ("i3", "col", self.D8, "pctr@7"),
                  ("i4", "pre", self.D8, "pctr@7"), ("i5", "load", self.D8, "pctr@7")]
        actions = [("i2", "col", "article_open", self.D8, "simulator")]
        excluded = [("col", "12/1 관심사 독자 100명"), ("pre", "수집기 12/9 관심사 독자(frontend #75)"), ("load", "12/1 부하 시험")]
        self.assertEqual(run_query(served, actions, excluded), [
            (self.D8, "collector", "a", True, "pctr@7", 3, 1, 1 / 3, 2), (self.D8, "real", "a", True, "pctr@7", 1, 0, 0.0, 1)])

    def test_collector_before_range_still_collector(self):
        # 범위(12/7~12/8) 전 action으로만 수집기임이 드러난 독자도 collector로 센다(collector_readers에 하한이 없다)
        served = [("i1", "old", self.D8, "pctr@7")]
        actions = [("x", "old", "article_open", "2026-11-29", "simulator")]
        self.assertEqual(run_query(served, actions, []), [(self.D8, "collector", "a", True, "pctr@7", 1, 0, 0.0, 1)])


class Arm(unittest.TestCase):
    D = "2026-12-08"

    def test_arm_matches_serving_bucket(self):
        # 독자 200명: SQL로 다시 계산한 arm이 serving/ab.py와 같은 식(py_bucket)의 arm과 모두 같다
        readers = [f"reader-{i}" for i in range(200)]
        served = [(f"i{i}", r, self.D, "pctr@10") for i, r in enumerate(readers)]
        got = {}
        for r in readers:
            rows = run_query([s for s in served if s[1] == r], [], [], ab=AB)
            got[r] = rows[0][2]
            # 두 arm 모두 pctr@10을 받은 지금(이미지 교체 전): control만 실험 중, treatment는 in_experiment=FALSE
            self.assertEqual(rows[0][3], rows[0][2] == "control")
        want = {r: "control" if py_bucket("pctr-ab-002", r) < 50 else "treatment" for r in readers}
        self.assertEqual(got, want)
        self.assertTrue(0 < sum(v == "treatment" for v in want.values()) < 200)   # 두 arm 모두 나온다

    def test_arm_only_on_recommended_rows(self):
        # 최신순·인기순 노출(model_version NULL)에는 arm을 붙이지 않는다
        r = "reader-0"
        arm = "control" if py_bucket("pctr-ab-002", r) < 50 else "treatment"
        served = [("i1", r, self.D, None), ("i2", r, self.D, "pctr@10")]
        self.assertEqual(run_query(served, [("i2", r, "article_open", self.D, "browser")], [], ab=AB), [
            (self.D, "real", None, None, None, 1, 0, 0.0, 1), (self.D, "real", arm, arm == "control", "pctr@10", 1, 1, 1.0, 1)])

    def test_in_experiment(self):
        # 실험 중: control 독자 pctr@11, treatment 독자 pctr_xgb@1 → TRUE
        # 실험 꺼짐: treatment 독자가 pctr@11 → FALSE. MODEL_URI 고정(models:/pctr/5, @ 없음) → 두 arm 모두 FALSE
        c = next(f"reader-{i}" for i in range(100) if py_bucket("pctr-ab-002", f"reader-{i}") < 50)
        t = next(f"reader-{i}" for i in range(100) if py_bucket("pctr-ab-002", f"reader-{i}") >= 50)
        served = [("i1", c, self.D, "pctr@11"), ("i2", t, self.D, "pctr_xgb@1"), ("i3", t, self.D, "pctr@11"),
                  ("i4", c, self.D, "models:/pctr/5"), ("i5", t, self.D, "models:/pctr/5")]
        got = {(r[2], r[4]): r[3] for r in run_query(served, [], [], ab=AB)}
        self.assertEqual(got, {("control", "pctr@11"): True, ("treatment", "pctr_xgb@1"): True,
                               ("treatment", "pctr@11"): False, ("control", "models:/pctr/5"): False,
                               ("treatment", "models:/pctr/5"): False})

    def test_out_of_experiment(self):
        rows = [{"in_experiment": True}, {"in_experiment": False}, {"in_experiment": None}]
        self.assertEqual(A.out_of_experiment(rows), [{"in_experiment": False}])

if __name__ == "__main__":
    unittest.main()
