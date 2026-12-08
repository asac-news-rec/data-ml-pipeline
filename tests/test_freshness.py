"""모델 신선도 벤치마크(training/freshness.py): 경과일 나누기, 그때 최신 버전 비교, 표 출력. 가짜 모델·데이터."""
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import pandas as pd
    import sklearn  # noqa: F401
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training import freshness as F
except ImportError as exc:
    raise unittest.SkipTest(f"train 묶음이 없다: {exc}")

T0 = pd.Timestamp("2026-12-01T00:00:00Z")


class FakeBooster:
    """feature_name·predict만 있는 가짜 LightGBM Booster. predict는 정해 둔 점수를 그대로 낸다."""

    def __init__(self, scores, names=None):
        self.scores, self.names, self.calls = np.asarray(scores, dtype=float), names, 0

    def feature_name(self):
        return self.names or F.feature_names()

    def predict(self, x):
        self.calls += 1
        return self.scores[: len(x)]


def frame(hours, labels):
    """served 시각(T0 기준 시간)과 label만 있는 평가 데이터. 피처 열은 행렬이 필요한 테스트에서만 붙인다."""
    return pd.DataFrame({"event_timestamp": [T0 + pd.Timedelta(hours=h) for h in hours], "label": labels})


class Versions(unittest.TestCase):
    def test_ranges_and_lists(self):
        self.assertEqual(F.parse_versions("1-3,5", [1, 2, 3, 4, 5]), [1, 2, 3, 5])

    def test_empty_means_all(self):
        self.assertEqual(F.parse_versions(None, [3, 1, 2]), [1, 2, 3])

    def test_unknown_version_stops(self):
        with self.assertRaises(SystemExit):
            F.parse_versions("1-4", [1, 2, 3])


class Window(unittest.TestCase):
    def test_label_wait_and_partitions(self):
        kst = timezone(timedelta(hours=9))
        w = F.eval_window(datetime(2026, 12, 1, 2, 30, tzinfo=kst), datetime(2026, 12, 8, 15, tzinfo=kst), 3)
        self.assertEqual(w["stop"], datetime(2026, 12, 8, 3, tzinfo=timezone.utc))   # 15시 KST - 3시간
        self.assertEqual(w["action_end"], datetime(2026, 12, 8, 6, tzinfo=timezone.utc))
        self.assertEqual(str(w["first_date"]), "2026-11-30")   # UTC 날짜로 시작
        self.assertEqual(str(w["last_date"]), "2026-12-08")
        self.assertEqual(w["valid_from"], w["stop"])   # entity_frame이 모든 행을 train으로 둔다

    def test_needs_timezone_and_range(self):
        with self.assertRaises(ValueError):
            F.eval_window(datetime(2026, 12, 1), datetime(2026, 12, 2), 3)
        utc = timezone.utc
        with self.assertRaises(ValueError):
            F.eval_window(datetime(2026, 12, 1, 2, tzinfo=utc), datetime(2026, 12, 1, 4, tzinfo=utc), 3)


class Table(unittest.TestCase):
    def setUp(self):
        # 0~47시간에 2시간마다 한 행씩 4묶음. v1은 T0, v2는 T0+24h에 만들어졌다.
        rng = np.random.default_rng(0)
        hours = np.arange(0, 48, 0.25)
        self.y = (rng.random(len(hours)) < 0.4).astype(int)
        self.df = frame(hours, self.y)
        good = self.y + rng.normal(0, 0.3, len(hours))   # 순위가 잘 맞는 점수
        self.models = [{"version": 1, "created": T0, "valid_auc": 0.7},
                       {"version": 2, "created": T0 + pd.Timedelta(hours=24), "valid_auc": 0.8}]
        self.preds = {1: rng.random(len(hours)), 2: good}

    def test_age_bins_follow_creation_time(self):
        table = F.freshness_table(self.df, self.models, self.preds, min_clicks=1)
        self.assertEqual(table[table.version == 1].age_days.tolist(), [0, 1])
        self.assertEqual(table[table.version == 2].age_days.tolist(), [0])
        self.assertEqual(table.rows.sum(), 96 + 96 + 96)
        self.assertEqual(table[table.version == 2].from_kst.item(), "12-02 09:00")

    def test_old_version_is_compared_with_newest_on_same_rows(self):
        table = F.freshness_table(self.df, self.models, self.preds, min_clicks=1).set_index(["version", "age_days"])
        old = table.loc[(1, 1)]
        self.assertEqual(old.fresh_versions, "v2")
        self.assertAlmostEqual(old.fresh_auc, table.loc[(2, 0)].auc)
        self.assertAlmostEqual(old.delta_auc, old.auc - old.fresh_auc)
        self.assertLess(old.delta_auc, 0)   # 무작위 점수인 v1이 v2보다 낮다
        self.assertEqual(table.loc[(1, 0)].delta_auc, 0)   # 그때 최신은 자기 자신
        self.assertAlmostEqual(old.self_drift, old.auc - table.loc[(1, 0)].auc)

    def test_rows_before_creation_are_not_counted(self):
        models = [{"version": 2, "created": T0 + pd.Timedelta(hours=24)}]
        table = F.freshness_table(self.df, models, {2: self.preds[2]}, min_clicks=1)
        self.assertEqual(table.rows.sum(), 96)

    def test_too_few_clicks_leave_auc_empty(self):
        table = F.freshness_table(frame([1, 2, 3], [1, 0, 0]), self.models[:1], {1: np.array([.9, .1, .2])},
                                  min_clicks=20)
        self.assertTrue(np.isnan(table.auc.item()))
        self.assertEqual((table.rows.item(), table.clicks.item()), (3, 1))

    def test_markdown_drops_weak_versions_from_summary(self):
        models = [self.models[0] | {"valid_auc": 0.50}, self.models[1]]
        table = F.freshness_table(self.df, models, self.preds, min_clicks=1)
        md = F.to_markdown(table, models, min_auc=0.55)
        self.assertIn("## 버전 × 경과일 AUC", md)
        self.assertIn("| v1 (0.5000) |", md)
        self.assertIn("요약에서 뺀 버전(학습 valid AUC < 0.55): v1", md)
        summary = md.split("## 경과일별 요약")[1]
        self.assertNotIn("| 1일 |", summary)   # 경과일 1일 칸은 v1뿐이라 요약이 비었다


class Metrics(unittest.TestCase):
    def test_auc_se_matches_hanley_mcneil(self):
        # A=0.75, 양성 300, 음성 7000 → 약 0.0165
        self.assertAlmostEqual(F.auc_se(0.75, 300, 7000), 0.0165, places=3)
        self.assertGreater(F.auc_se(0.75, 30, 700), F.auc_se(0.75, 300, 7000))


class Matrix(unittest.TestCase):
    def rows(self, n):
        df = pd.DataFrame({c: np.arange(n, dtype=float) for c in F.feature_names()[:9]})
        df["u_emb"] = [np.ones(768)] * n
        df["a_emb"] = [None] * n   # cold 임베딩
        return df

    def test_same_columns_build_matrix_once(self):
        df = self.rows(3)
        a, b = FakeBooster([.1, .2, .3]), FakeBooster([.3, .2, .1])
        models = [{"version": 1, "booster": a}, {"version": 2, "booster": b}]
        with mock.patch.object(F, "to_matrix", wraps=F.to_matrix) as to_matrix:
            preds = F.predict_all(df, models)
        to_matrix.assert_called_once()
        self.assertEqual(to_matrix.call_args.args[0].shape, (3, 11))
        np.testing.assert_array_equal(preds[2], [.3, .2, .1])

    def test_unknown_columns_without_legacy_support_fail(self):
        def old_to_matrix(df):   # names 인자가 없는(옛 열 처리가 없는) serving/matrix.py
            return df

        with mock.patch.object(F, "to_matrix", old_to_matrix):
            with self.assertRaises(ValueError):
                F.matrix_for(self.rows(2), ["x"] + F.feature_names())

    def test_other_columns_use_legacy_to_matrix(self):
        names = ["legacy_col"] + F.feature_names()   # 지금 열과 다른 옛 모델 열
        with mock.patch.object(F, "to_matrix", return_value="legacy-x") as to_matrix:
            self.assertEqual(F.matrix_for("df", names), "legacy-x")
        to_matrix.assert_called_once_with("df", names)


if __name__ == "__main__":
    unittest.main()
