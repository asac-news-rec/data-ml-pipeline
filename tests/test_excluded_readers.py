"""시험 독자 목록: 받은 파일 형식별로 reader_id를 꺼내고, 중복·잘못된 값을 거른다."""
import json
import sys
import tempfile
import unittest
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

    def test_merge_only_inserts_new_readers(self):
        self.assertIn("WHEN NOT MATCHED THEN", E.MERGE)
        self.assertNotIn("WHEN MATCHED", E.MERGE)
        self.assertIn("CREATE TABLE IF NOT EXISTS", E.DDL)


if __name__ == "__main__":
    unittest.main()
