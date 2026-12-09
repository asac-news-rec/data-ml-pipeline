"""시험 독자 목록: 받은 파일 형식별로 reader_id를 꺼내고, 중복·잘못된 값을 거른다."""
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import excluded_readers as E

A = "01a22ff9-40f9-73c1-9ec5-dbb712b31f50"
B = "01a2307f-eede-7389-a75f-eb63d6a14c73"


class ReadIds(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def write(self, name, text):
        p = self.dir / name
        p.write_text(text, encoding="utf-8")
        return p

    def test_load_test_exclusions_json(self):
        p = self.write("k6-exclusions-v2.json", json.dumps({"reader_ids": [A], "event_ids": ["e1"]}))
        self.assertEqual(E.read_ids(p), [A])

    def test_interest_readers_json(self):
        p = self.write("readers.json", json.dumps({"readers": [{"reader_id": B, "persona": "synthetic-tech"}]}))
        self.assertEqual(E.read_ids(p), [B])

    def test_csv_with_or_without_header(self):
        self.assertEqual(E.read_ids(self.write("a.csv", f"reader_id\n{A}\n\n{B}\n")), [A, B])
        self.assertEqual(E.read_ids(self.write("b.csv", f"{A}\n")), [A])

    def test_bad_values_stop(self):
        with self.assertRaises(ValueError):
            E.read_ids(self.write("x.json", json.dumps({"event_ids": [A]})))
        with self.assertRaises(ValueError):
            E.read_ids(self.write("y.csv", "reader_id\n' OR 1=1 --\n"))
        with self.assertRaises(ValueError):
            E.read_ids(self.write("z.json", json.dumps({"reader_ids": [None]})))

    def test_collect_dedups_and_keeps_first_file(self):
        p1 = self.write("1.json", json.dumps({"reader_ids": [B, A]}))
        p2 = self.write("2.csv", f"{A}\n")
        self.assertEqual(E.collect([p1, p2]), [(A, "1.json"), (B, "1.json")])

    def test_dry_run_needs_no_bigquery(self):
        p = self.write("1.json", json.dumps({"reader_ids": [A]}))
        E.main(["--dry-run", "--reason", "test", str(p)])

    def test_empty_lists(self):
        empty = self.write("smoke-exclusions.json", json.dumps({"reader_ids": []}))
        header = self.write("h.csv", "reader_id\n")
        self.assertEqual(E.read_ids(empty), [])
        self.assertEqual(E.read_ids(header), [])
        full = self.write("1.json", json.dumps({"reader_ids": [A]}))
        self.assertEqual(E.collect([empty, full, header]), [(A, "1.json")])
        with self.assertRaises(ValueError):
            E.read_ids(self.write("bad.json", json.dumps({"reader_ids": A})))

    def test_empty_input_never_touches_bigquery(self):
        # GCP_PROJECT_ID 없이도 끝나야 한다: 빈 목록이면 BigQuery 클라이언트를 만들기 전에 멈춘다.
        empty = self.write("smoke-exclusions.json", json.dumps({"reader_ids": []}))
        with mock.patch.dict("os.environ", {}, clear=True):
            E.main(["--reason", "test", str(empty)])

    def test_merge_only_inserts_new_readers(self):
        self.assertIn("WHEN NOT MATCHED THEN", E.MERGE)
        self.assertIn("CREATE TABLE IF NOT EXISTS", E.DDL)
        # 이미 있는 독자는 reason을 '수집기'로 다시 등록할 때만 바꾸고, 그 밖에는 처음 reason을 남긴다
        matched = [l for l in E.MERGE.splitlines() if l.startswith("WHEN MATCHED")]
        self.assertEqual(matched, ["WHEN MATCHED AND STARTS_WITH(@reason, '수집기') "
                                   "AND NOT STARTS_WITH(t.reason, '수집기') THEN"])
        self.assertIn("UPDATE SET reason = CONCAT(@reason, ' (이전: ', t.reason, ')')", E.MERGE)
        self.assertNotIn("DELETE", E.MERGE)


if __name__ == "__main__":
    unittest.main()
