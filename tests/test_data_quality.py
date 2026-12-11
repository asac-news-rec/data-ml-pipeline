"""학습 전 데이터 품질 검사: 기준을 벗어나면 학습·MLflow 등록 전에 멈춘다."""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
    import data_quality as Q
except ImportError as exc:
    raise unittest.SkipTest(f"pandas가 없다: {exc}")

SMALL = Q.Limits(min_rows=10, min_valid_rows=5, min_readers=3, min_articles=3)


def frame(n=100, valid=40, ctr=0.04, readers=10, articles=20, cold=0.2):
    """평소 모양의 작은 training set. 기준은 SMALL로 낮춰 쓴다."""
    rng = np.random.default_rng(0)
    label = np.zeros(n, dtype=int)
    for part in (np.arange(n - valid), np.arange(n - valid, n)):   # train·valid 모두 같은 클릭 비율, 고르게 퍼뜨린다
        label[part[np.linspace(0, len(part) - 1, max(1, round(len(part) * ctr))).round().astype(int)]] = 1
    emb = [rng.random(4).astype(np.float32) for _ in range(n)]
    return pd.DataFrame({
        "reader_id": [f"r{i % readers}" for i in range(n)],
        "article_id": [f"a{i % articles}" for i in range(n)],
        "event_timestamp": pd.date_range("2026-12-01", periods=n, freq="min", tz="UTC"),
        "label": label,
        "split": ["train"] * (n - valid) + ["valid"] * valid,
        "position": np.arange(n) % 10, "hour": np.arange(n) % 24,
        "category": np.ones(n), "article_age_h": np.ones(n), "a_emb": emb,
        "u_emb": [None if i < n * cold else e for i, e in enumerate(emb)],
        "hours_since_last_click": [np.nan if i < n * cold else 1.0 for i in range(n)],
    })


def found(df, limits=SMALL):
    return Q.problems(df, Q.measure(df), limits)


class Checks(unittest.TestCase):
    def test_normal_frame_passes(self):
        with redirect_stdout(io.StringIO()) as out:
            stats = Q.check(frame(), SMALL)
        self.assertEqual(stats["rows"], 100)
        self.assertAlmostEqual(stats["null_u_emb"], 0.2)
        self.assertIn("통과", out.getvalue())

    def test_counts_below_minimum(self):
        self.assertTrue(any(p.startswith("rows ") for p in found(frame(n=8, valid=4))))
        self.assertTrue(any(p.startswith("valid_rows") for p in found(frame(valid=3))))
        self.assertTrue(any(p.startswith("readers") for p in found(frame(readers=2))))
        self.assertTrue(any(p.startswith("articles") for p in found(frame(articles=2))))

    def test_click_ratio_range(self):
        self.assertTrue(any("valid_ctr" in p for p in found(frame(ctr=0.5))))   # label join 중복 등
        df = frame()
        df.loc[df["split"] == "valid", "label"] = 0
        self.assertTrue(any("valid_ctr" in p for p in found(df)))              # 최근 클릭이 끊김
        self.assertEqual(found(frame(n=1100, valid=100, ctr=0.01)), [])        # 경계(min_ctr 1%)는 통과

    def test_empty_embedding_counts_as_null(self):
        df = frame()
        df["a_emb"] = [np.array([], dtype=np.float32)] * 10 + list(df["a_emb"][10:])   # 10% 빈 배열
        self.assertTrue(any(p.startswith("a_emb null 비율 10.00%") for p in found(df)))

    def test_all_cold_readers_fail(self):
        self.assertTrue(any(p.startswith("u_emb null") for p in found(frame(cold=1.0))))

    def test_required_columns_have_no_nulls(self):
        df = frame()
        df.loc[3, "reader_id"] = None
        self.assertIn("reader_id null 비율 1.00% > 상한 0%", found(df))
        self.assertIn("category 열이 없다", found(frame().drop(columns=["category"])))

    def test_label_must_be_binary(self):
        df = frame()
        df.loc[0, "label"] = 2
        self.assertTrue(any(p.startswith("label에") for p in found(df)))

    def test_check_raises_with_every_reason(self):
        df = frame(readers=2, ctr=0.5)
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(Q.DataQualityError) as ctx:
            Q.check(df, SMALL)
        self.assertIn("readers", str(ctx.exception))
        self.assertIn("ctr", str(ctx.exception))
        self.assertEqual(out.getvalue().count("데이터 품질 실패:"), 3)   # readers, train_ctr, valid_ctr

    def test_default_limits_match_production_floor(self):
        """README 근거 표의 실제 값(12/1·12/6·12/8 실행)은 모두 통과해야 한다."""
        limits = Q.Limits()
        self.assertLessEqual(limits.min_rows, 10_906)
        self.assertLessEqual(limits.min_valid_rows, 6_951)
        self.assertLessEqual(limits.min_readers, 193)
        self.assertLessEqual(limits.min_articles, 506)
        self.assertTrue(limits.min_ctr <= 0.0327 and 0.0475 <= limits.max_ctr)
        self.assertGreaterEqual(limits.max_null["u_emb"], 0.5747)
        self.assertGreaterEqual(limits.max_null["category"], 0.0005)


class CollectionStopped(unittest.TestCase):
    """정상적인 저트래픽(클릭이 조금 있다)과 수집 중단(valid 클릭·impression 0건)을 구분한다."""

    def test_normal_and_low_traffic_are_not_stopped(self):
        self.assertIsNone(Q.collection_stopped(frame()))
        self.assertIsNone(Q.collection_stopped(frame(n=60, valid=30, ctr=0.04)))   # valid 클릭 1건

    def test_zero_valid_clicks_is_stopped(self):
        df = frame()
        df.loc[df["split"] == "valid", "label"] = 0
        self.assertIn("clean.actions", Q.collection_stopped(df))

    def test_no_valid_impressions_is_stopped(self):
        df = frame()
        self.assertIn("clean.served", Q.collection_stopped(df[df["split"] == "train"]))
        self.assertIn("clean.served", Q.collection_stopped(df.iloc[0:0]))

    def test_partial_click_drop_is_stopped(self):
        """valid impression이 평소만큼(min_valid_rows 이상) 있는데 클릭 비율이 하한보다 낮으면 99로 넘기지 않는다."""
        df = frame(n=1100, valid=600, ctr=0.005)   # valid 600행에 클릭 3건(0.5%)
        self.assertIn("클릭 로그 일부", Q.collection_stopped(df, SMALL))
        self.assertIsNone(Q.collection_stopped(df))   # 기본 기준(valid 3,000행)보다 적으면 저트래픽이다
        self.assertIsNone(Q.collection_stopped(frame(n=1100, valid=600, ctr=0.01), SMALL))   # 경계는 통과

    def test_upstream_late_hint(self):
        df = frame()
        df.loc[df["split"] == "valid", "label"] = 0
        self.assertIn("Clear", Q.collection_stopped(df))
        self.assertIn("Clear", Q.collection_stopped(df.iloc[0:0]))

    def test_missing_read_columns_are_stopped_not_keyerror(self):
        """reader_id·article_id·split·label이 없으면 KeyError(종료 코드 1, 재시도) 대신 이유를 돌려준다."""
        for cols in (["reader_id"], ["article_id"], ["reader_id", "article_id"], ["split"], ["label"]):
            df = frame().drop(columns=cols)
            reason = Q.collection_stopped(df)
            self.assertIn("열이 없다", reason)
            for col in cols:
                self.assertIn(col, reason)
            with redirect_stdout(io.StringIO()) as out, self.assertRaises(Q.DataQualityError):
                Q.check(df, SMALL)
            self.assertIn("데이터 품질 실패: training set에", out.getvalue())
        self.assertIsNone(Q.missing_columns(frame()))

    def test_zero_train_clicks_with_recent_clicks_is_not_stopped(self):
        df = frame()
        df.loc[df["split"] == "train", "label"] = 0
        self.assertIsNone(Q.collection_stopped(df))


class ConfigMismatch(unittest.TestCase):
    """기준값은 train_include_simulator=true 기준이다. 다르면 BigQuery 조회 전에 97로 멈춘다."""

    def test_mismatch(self):
        self.assertTrue(Q.BASELINE_INCLUDE_SIMULATOR)
        self.assertIsNone(Q.config_mismatch(True))
        self.assertIn("train_include_simulator=false", Q.config_mismatch(False))

    def test_build_stops_before_bigquery(self):
        try:
            import build_training_set as B
            from google.cloud import bigquery
            import feast  # noqa: F401
        except ImportError as exc:
            self.skipTest(f"학습 데이터 묶음이 없다: {exc}")
        env = {"GCP_PROJECT_ID": "p", "TRAIN_END": "2026-12-08T17:30:00+00:00",
               "DATA_VALID_FROM": "2026-11-27T06:00Z", "TRAIN_INCLUDE_SIMULATOR": "false"}
        with mock.patch.dict("os.environ", env), mock.patch.object(bigquery, "Client") as client, \
                redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as ctx:
            B.main()
        self.assertEqual(ctx.exception.code, Q.EXIT_CODE)
        client.assert_not_called()
        self.assertIn("데이터 품질 실패: train_include_simulator=false", out.getvalue())


class BuildStopsBeforeFeatures(unittest.TestCase):
    """build_training_set.py: Feast 조회 전, 수집 중단은 97(failed), train 구간 없음은 99(skip)."""

    def setUp(self):
        import build_training_set as B
        self.stop = B.stop_before_features

    def test_codes(self):
        df = frame()
        self.assertIsNone(self.stop(df))
        stopped = df.copy()
        stopped.loc[stopped["split"] == "valid", "label"] = 0
        self.assertEqual(self.stop(stopped)[0], Q.EXIT_CODE)
        self.assertEqual(self.stop(stopped.iloc[0:0])[0], Q.EXIT_CODE)   # 학습 창 전체 impression 0건
        self.assertEqual(self.stop(df[df["split"] == "valid"])[0], 99)
        self.assertEqual(self.stop(df.drop(columns=["article_id"]))[0], Q.EXIT_CODE)   # 형식 변경


class TrainStopsBeforeMlflow(unittest.TestCase):
    """train_lgbm.main의 종료 코드. 품질 실패(97)는 학습·MLflow 등록 전에 멈춘다(champion 교체 없음)."""

    def run_main(self, df, min_clicks):
        try:
            import train_lgbm as T
        except ImportError as exc:
            self.skipTest(f"train 묶음이 없다: {exc}")
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ts.parquet"
            df.to_parquet(path, index=False)
            argv = ["train_lgbm.py", "--training-set", str(path), "--model-out", str(Path(tmp) / "m.txt"),
                    "--min-clicks", str(min_clicks)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(T, "log_mlflow") as log, \
                    mock.patch.object(T, "to_matrix") as matrix, redirect_stdout(io.StringIO()) as out, \
                    self.assertRaises(SystemExit) as ctx:
                T.main()
            log.assert_not_called()
            matrix.assert_not_called()
            self.assertFalse((Path(tmp) / "m.txt").exists())
        return ctx.exception.code, out.getvalue()

    def test_quality_failure_exits_97(self):
        df = frame(n=200, valid=80, ctr=0.1)   # 클릭은 충분하지만 기본 기준(행 5,000 이상)에 못 미친다
        code, out = self.run_main(df, min_clicks=1)
        self.assertEqual(code, Q.EXIT_CODE)
        self.assertIn("데이터 품질 실패: rows", out)

    def test_zero_valid_clicks_fails_before_low_click_skip(self):
        """valid 클릭 0건은 클릭 부족(99, skip)이 아니라 수집 중단(97, failed)이다."""
        df = frame(n=200, valid=80, ctr=0.1)
        df.loc[df["split"] == "valid", "label"] = 0
        code, out = self.run_main(df, min_clicks=20)
        self.assertEqual(code, Q.EXIT_CODE)
        self.assertIn("clean.actions", out)

    def test_partial_click_drop_fails_before_low_click_skip(self):
        """valid 3,000행 이상에 클릭 비율 0.3%(9건)는 클릭 부족(99, skip)이 아니라 97이다."""
        df = frame(n=4000, valid=3000, ctr=0.003)
        code, out = self.run_main(df, min_clicks=20)
        self.assertEqual(code, Q.EXIT_CODE)
        self.assertIn("클릭 로그 일부", out)

    def test_missing_reader_or_article_column_exits_97(self):
        for col in ("reader_id", "article_id", "split"):
            code, out = self.run_main(frame(n=200, valid=80, ctr=0.1).drop(columns=[col]), min_clicks=1)
            self.assertEqual(code, Q.EXIT_CODE)
            self.assertIn(f"데이터 품질 실패: training set에 {col} 열이 없다", out)

    def test_low_but_nonzero_clicks_still_skip(self):
        df = frame(n=200, valid=80, ctr=0.05)   # valid 클릭 4건: 정상적인 저트래픽
        code, out = self.run_main(df, min_clicks=20)
        self.assertEqual(code, 99)
        self.assertIn("클릭이 부족하다", out)


if __name__ == "__main__":
    unittest.main()
