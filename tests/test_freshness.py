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


class FreshCandidates(unittest.TestCase):
    """fresh 기준 후보(등록된 전체 버전 중 min_auc 이상)와 표에 낼 버전(--versions)을 나눈다."""

    def setUp(self):
        # 0~72시간. v1(약함)=T0, v2=T0+24h, v3(약함)=T0+36h, v4=T0+48h. 점수: v2·v4는 잘 맞고, v1·v3은 무작위.
        rng = np.random.default_rng(1)
        hours = np.arange(0, 72, 0.25)
        self.y = (rng.random(len(hours)) < 0.4).astype(int)
        self.df = frame(hours, self.y)
        self.models = {
            1: {"version": 1, "created": T0, "valid_auc": 0.50},
            2: {"version": 2, "created": T0 + pd.Timedelta(hours=24), "valid_auc": 0.70},
            3: {"version": 3, "created": T0 + pd.Timedelta(hours=36), "valid_auc": 0.52},
            4: {"version": 4, "created": T0 + pd.Timedelta(hours=48), "valid_auc": 0.75},
        }
        self.preds = {1: rng.random(len(hours)), 2: self.y + rng.normal(0, 0.3, len(hours)),
                      3: rng.random(len(hours)), 4: self.y + rng.normal(0, 0.2, len(hours))}
        self.candidates = F.fresh_candidates(list(self.models.values()), min_auc=0.55)

    def test_candidates_drop_weak_and_missing_auc(self):
        models = list(self.models.values()) + [{"version": 5, "created": T0, "valid_auc": None},
                                               {"version": 6, "created": T0, "valid_auc": float("nan")}]
        self.assertEqual([m["version"] for m in F.fresh_candidates(models, 0.55)], [2, 4])

    def test_fresh_is_newest_passing_version_at_each_time(self):
        when = pd.to_datetime(self.df["event_timestamp"], utc=True)
        _, which = F.fresh_predictions(when, self.candidates, self.preds)
        hours = (when - T0).dt.total_seconds().to_numpy() / 3600
        self.assertTrue((which[hours < 24] == 0).all())          # v1은 약해서 후보가 아니다
        self.assertTrue((which[(hours >= 24) & (hours < 48)] == 2).all())   # v3(36h)은 약해서 v2가 그대로 최신
        self.assertTrue((which[hours >= 48] == 4).all())

    def test_output_versions_do_not_limit_fresh_candidates(self):
        # --versions 2만 골라도 48h 이후 fresh는 v4다. 예전에는 v2가 자기 자신과 비교돼 delta_auc가 0이었다.
        table = F.freshness_table(self.df, [self.models[2]], self.preds, min_clicks=1,
                                  candidates=self.candidates).set_index(["version", "age_days"])
        self.assertEqual(table.index.get_level_values("version").unique().tolist(), [2])
        old = table.loc[(2, 1)]
        self.assertEqual(old.fresh_versions, "v4")
        self.assertNotEqual(old.delta_auc, 0)
        np.testing.assert_allclose(old.fresh_auc, F._metrics(self.y[192:], self.preds[4][192:], 1)["auc"])

    def test_weak_version_is_never_fresh(self):
        table = F.freshness_table(self.df, [self.models[2]], self.preds, min_clicks=1,
                                  candidates=self.candidates).set_index(["version", "age_days"])
        self.assertEqual(table.loc[(2, 0)].fresh_versions, "v2")   # v3(약함)이 만들어진 뒤에도 v2
        self.assertEqual(table.loc[(2, 0)].delta_auc, 0)

    def test_rows_without_candidate_compare_on_rows_that_have_one(self):
        # v1(약함) 0일 칸(0~24h)에는 후보가 없고, 1일 칸(24~48h)은 전부 v2가 fresh다.
        table = F.freshness_table(self.df, [self.models[1]], self.preds, min_clicks=1,
                                  candidates=self.candidates).set_index(["version", "age_days"])
        first = table.loc[(1, 0)]
        self.assertEqual((first.fresh_rows, first.fresh_versions), (0, ""))
        self.assertTrue(np.isnan(first.delta_auc))
        self.assertEqual(table.loc[(1, 1)].fresh_rows, table.loc[(1, 1)].rows)

    def test_markdown_lists_candidates(self):
        table = F.freshness_table(self.df, [self.models[2]], self.preds, min_clicks=1, candidates=self.candidates)
        md = F.to_markdown(table, [self.models[2]], 0.55, self.candidates)
        self.assertIn("fresh 비교 기준 후보(등록된 전체 버전 중 학습 valid AUC >= 0.55): v2, v4", md)


class EvalSetCache(unittest.TestCase):
    """--eval-set 캐시는 생성 조건(<파일>.meta.json)이 지금 실행과 같을 때만 다시 쓴다."""

    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "eval.parquet"
        kst = timezone(timedelta(hours=9))
        self.start, self.end = datetime(2026, 12, 1, 2, 30, tzinfo=kst), datetime(2026, 12, 8, 15, tzinfo=kst)
        self.want = F.eval_meta(self.start, self.end, 3, False, "clean")
        self.builds = 0

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        self.builds += 1
        return pd.DataFrame({"event_timestamp": [T0], "label": [self.builds]})

    def load(self, want, rebuild=False):
        with mock.patch("builtins.print"):
            return F.load_or_build_eval_set(self.path, want, rebuild, self.build)

    def test_meta_is_utc_and_saved_next_to_parquet(self):
        self.assertEqual(self.want["start"], "2026-11-30T17:30:00+00:00")
        self.load(self.want)
        meta = __import__("json").loads(F.meta_path(self.path).read_text())
        self.assertEqual(F.meta_path(self.path).name, "eval.parquet.meta.json")
        self.assertEqual(meta, self.want | {"rows": 1})

    def test_same_conditions_reuse_cache(self):
        self.load(self.want)
        same = F.eval_meta(self.start.astimezone(timezone.utc), self.end, 3, False, "clean")   # 시간대만 다름
        self.assertEqual(self.load(same).label.item(), 1)
        self.assertEqual(self.builds, 1)

    def test_each_changed_condition_stops(self):
        self.load(self.want)
        changes = {"start": F.eval_meta(self.start + timedelta(hours=1), self.end, 3, False, "clean"),
                   "end": F.eval_meta(self.start, self.end + timedelta(hours=1), 3, False, "clean"),
                   "label_wait_hours": F.eval_meta(self.start, self.end, 6, False, "clean"),
                   "include_simulator": F.eval_meta(self.start, self.end, 3, True, "clean"),
                   "clean_dataset": F.eval_meta(self.start, self.end, 3, False, "dev_clean")}
        for key, want in changes.items():
            with self.subTest(key=key), self.assertRaises(SystemExit) as ctx:
                self.load(want)
            self.assertIn(key, str(ctx.exception))
        self.assertEqual(self.builds, 1)

    def test_cache_without_meta_stops(self):
        self.build().to_parquet(self.path, index=False)   # 메타 없이 남은 옛 캐시
        with self.assertRaises(SystemExit) as ctx:
            self.load(self.want)
        self.assertIn("--rebuild-eval-set", str(ctx.exception))

    def test_rebuild_overwrites_cache_and_meta(self):
        self.load(self.want)
        other = F.eval_meta(self.start, self.end, 3, True, "clean")
        self.assertEqual(self.load(other, rebuild=True).label.item(), 2)
        self.assertEqual(self.load(other).label.item(), 2)   # 새 조건으로는 다시 쓴다
        with self.assertRaises(SystemExit):
            self.load(self.want)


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
