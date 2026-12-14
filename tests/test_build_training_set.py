"""학습 데이터: 시간 범위, 파티션 날짜, split, 쿼리의 시점 제한."""
import re
import sqlite3
import sys
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import build_training_set as B


class Window(unittest.TestCase):
    def test_window(self):
        w = B.window(datetime(2026, 11, 25, 17, 30, tzinfo=timezone.utc), 14, 24, 3)
        self.assertEqual(w["stop"], datetime(2026, 11, 25, 14, 30, tzinfo=timezone.utc))
        self.assertEqual(w["valid_from"], datetime(2026, 11, 24, 14, 30, tzinfo=timezone.utc))
        self.assertEqual((w["first_date"], w["last_date"], w["action_last_date"]),
                         (date(2026, 11, 11), date(2026, 11, 25), date(2026, 11, 26)))

    def test_data_valid_from_moves_start_only_when_later(self):
        end = datetime(2026, 11, 28, 17, 30, tzinfo=timezone.utc)
        early = B.window(end, 14, 24, 3, datetime(2026, 1, 1, tzinfo=timezone.utc))
        self.assertEqual(early["start"], B.window(end, 14, 24, 3)["start"])
        since = datetime(2026, 11, 26, 5, 0, tzinfo=timezone.utc)
        w = B.window(end, 14, 24, 3, since)
        self.assertEqual(w["start"], since)
        self.assertFalse(w["short"])

    def test_data_valid_from_after_valid_start_is_short(self):
        end = datetime(2026, 11, 26, 17, 30, tzinfo=timezone.utc)      # valid는 11/25 14:30 UTC부터
        w = B.window(end, 14, 24, 3, datetime(2026, 11, 26, 5, 0, tzinfo=timezone.utc))
        self.assertTrue(w["short"])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            B.window(datetime(2026, 11, 25), 14, 24, 3)
        with self.assertRaises(ValueError):
            B.window(datetime(2026, 11, 25, tzinfo=timezone.utc), 1, 24, 3)

    def test_query_is_bounded(self):
        for text in ("served_date BETWEEN", "event_date BETWEEN", "event_time < @action_end",
                     "@include_simulator OR COALESCE(s.model_version, '') != 'simulator'"):
            self.assertIn(text, B.QUERY)
        self.assertNotIn("SELECT *", B.QUERY)

    def test_query_drops_test_readers_by_reader(self):
        # 시험 독자는 독자 단위로 뺀다: 클릭 여부(label)와 상관없이 served 행 자체를 거른다(#67).
        where = B.QUERY.split("WHERE s.served_date", 1)[1]
        self.assertIn("NOT IN (SELECT reader_id FROM `{clean}.excluded_readers` WHERE reader_id IS NOT NULL)", where)
        self.assertIn("COALESCE(s.reader_id, '') IN (SELECT reader_id FROM collector_readers)", where)
        # 수집기 독자 조건은 @include_simulator로 풀리지 않는다.
        self.assertNotIn("@include_simulator OR COALESCE(s.reader_id", where)
        collector = B.QUERY.split("collector_readers AS (", 1)[1].split(")", 1)[0]
        for text in ("source = 'simulator'", "reader_id IS NOT NULL", "event_date <= @action_last_date"):
            self.assertIn(text, collector)

    def test_entity_frame(self):
        try:
            import pandas as pd
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        rows = pd.DataFrame({"event_timestamp": ["2026-11-25T00:00:00.500Z", "2026-11-25T01:00:00Z"], "label": [0, 1]})
        df = B.entity_frame(rows.assign(event_timestamp=pd.to_datetime(rows.event_timestamp, format="ISO8601")),
                            datetime(2026, 11, 25, 1, tzinfo=timezone.utc))
        self.assertEqual(df["split"].tolist(), ["train", "valid"])
        self.assertAlmostEqual(df["request_ts"][0], 1795564800.5)
        self.assertTrue(df["row_id"].is_unique)


    def test_sample_fit_drops_only_fit_negatives(self):
        # fit negative만 Feast 피처를 붙이기 전에 1:1로 줄이고 calib·valid는 모두 남긴다(#114).
        try:
            import numpy as np  # noqa: F401
            import pandas as pd
            import train_lgbm as T
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        when = pd.date_range("2026-11-25", periods=40, freq="min", tz="UTC")
        label = [1 if i % 10 == 0 else 0 for i in range(40)]
        rows = pd.DataFrame({"event_timestamp": when, "label": label})
        entity = B.entity_frame(rows, when[30].to_pydatetime())   # train 30행, valid 10행
        out = B.sample_fit(entity, 0.1, 42)
        fit, calib, valid = T.split_calibration(entity, 0.1)
        self.assertEqual(int((out["part"] == "calib").sum()), int(calib.sum()))
        self.assertEqual(int((out["part"] == "valid").sum()), int(valid.sum()))
        fit_rows = out[out["part"] == "fit"]
        self.assertEqual(int(fit_rows["label"].sum()), int(entity.loc[fit, "label"].sum()))
        self.assertEqual(int((fit_rows["label"] == 0).sum()), int(fit_rows["label"].sum()))
        self.assertTrue(set(out["row_id"]) <= set(entity["row_id"]))
        self.assertTrue(out["row_id"].is_monotonic_increasing)
        # 학습 스크립트가 다시 나눠도 part 그대로다.
        f2, c2, v2 = T.split_calibration(out, 0.1)
        self.assertEqual(out.loc[c2, "row_id"].tolist(), entity.loc[calib, "row_id"].tolist())

def run_query(served, actions, excluded, include_simulator=False):
    """B.QUERY를 SQLite로 돌린다. BigQuery 문법(백틱, IF, @파라미터)만 바꾸고 조건은 그대로 쓴다."""
    w = B.window(datetime(2026, 12, 4, 17, 30, tzinfo=timezone.utc), 3, 24, 3)
    q = B.QUERY.format(clean="clean").replace("`clean.", "").replace("`", "").replace("IF(", "IIF(")
    params = {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in w.items() if k != "short"}
    params["include_simulator"] = include_simulator
    q = re.sub(r"@(\w+)", r":\1", q)
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE served (impression_id, reader_id, article_id, position, served_at, served_date, model_version)")
    db.execute("CREATE TABLE actions (impression_id, reader_id, event_type, event_time, event_date, source)")
    db.execute("CREATE TABLE excluded_readers (reader_id)")
    day, at = w["last_date"].isoformat(), (w["stop"] - timedelta(hours=1)).isoformat()
    db.executemany("INSERT INTO served VALUES (?, ?, 'a1', 1, ?, ?, ?)",
                   [(imp, rid, at, day, mv) for imp, rid, mv in served])
    db.executemany("INSERT INTO actions VALUES (?, ?, 'article_open', ?, ?, ?)",
                   [(imp, rid, f"{d}T00:00:00+00:00", d, src) for imp, rid, d, src in actions])
    db.executemany("INSERT INTO excluded_readers VALUES (?)", [(r,) for r in excluded])
    return {row[0]: row[5] for row in db.execute(q, params)}   # impression_id -> label


class ExcludeReaders(unittest.TestCase):
    """독자 단위 제외(#67). 시험 독자의 노출은 클릭이 없어도(label=0) 빠져야 한다."""
    DAY = "2026-12-04"

    def test_excluded_reader_served_only_is_dropped(self):
        got = run_query([("i1", "test", "m1"), ("i2", "real", "m1")], [], ["test"])
        self.assertEqual(got, {"i2": 0})

    def test_excluded_reader_drops_click_and_no_click(self):
        got = run_query([("i1", "test", "m1"), ("i2", "test", "m1")], [("i1", "test", self.DAY, "browser")], ["test"])
        self.assertEqual(got, {})

    def test_collector_reader_no_click_rows_are_dropped(self):
        got = run_query([("i1", "col", "m1"), ("i2", "col", "m1"), ("i3", "real", "m1")],
                        [("i1", "col", self.DAY, "simulator")], [])
        self.assertEqual(got, {"i3": 0})

    def test_collector_action_before_window_still_drops(self):
        got = run_query([("i1", "col", "m1")], [("old", "col", "2026-11-20", "simulator")], [])
        self.assertEqual(got, {})

    def test_collector_dropped_even_with_include_simulator(self):
        got = run_query([("i1", "col", "m1")], [("i1", "col", self.DAY, "simulator")], [], include_simulator=True)
        self.assertEqual(got, {})

    def test_dml_simulator_follows_include_flag(self):
        served = [("i1", "sim", "simulator")]
        actions = [("i1", "sim", self.DAY, "simulator")]
        self.assertEqual(run_query(served, actions, []), {})
        self.assertEqual(run_query(served, actions, [], include_simulator=True), {"i1": 1})

    def test_null_reader_ids_do_not_drop_everything(self):
        got = run_query([("i1", "real", "m1"), ("i2", None, "m1")], [("x", None, self.DAY, "simulator")], [None])
        self.assertEqual(got, {"i1": 0, "i2": 0})


if __name__ == "__main__":
    unittest.main()
