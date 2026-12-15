"""추천 피드 /v1/recommend: 후보 고르기, 페이지 나누기, 커서 오류, 실패 응답."""
import json
import unittest
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    from fastapi import HTTPException
    from pydantic import ValidationError
    from serving import app as A
    from serving import examples
    from serving import recommend as R
    from serving.ab import Arm, Config, Router
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")

from transform.export_candidates import candidates_path, to_payload

# 45개: 정치 30(북한 10), 경제 15. published_at이 클수록 최신이다.
ARTICLES = [{"article_id": f"news-{i:032x}", "category": "정치" if i < 30 else "경제",
             "subcategory": "북한" if i < 10 else None, "published_at": f"2026-11-26T{i // 60:02d}:{i % 60:02d}:00+00:00"}
            for i in range(45)]


def pool(articles=ARTICLES) -> R.CandidatePool:
    """읽어 둔 후보 목록. 서버에서는 시작 때와 백그라운드 작업(serving/refresh.py)이 load()를 부른다."""
    p = R.CandidatePool("x", reader=lambda _: json.dumps({"generated_at": "t", "articles": articles}))
    p.load()
    return p


def scores_by_id(online_ids):
    """기사 번호가 클수록 점수가 높다(0.01 간격)."""
    return np.array([int(a[5:], 16) / 100 for a in online_ids])


def first_deploy_router(model):
    """첫 배포: treatment 모델(pctr_xgb@champion)이 MLflow에 없다. serving/ab.py load_router를 그대로 거친다."""
    from serving import ab

    class NoAlias(Exception):
        error_code = "INVALID_PARAMETER_VALUE"

    def make_model(uri=None):
        if uri == "models:/pctr_xgb@champion":
            return MagicMock(load=MagicMock(side_effect=NoAlias("alias 없음")))
        return model

    with patch.dict("os.environ", {"MODEL_URI": "models:/pctr@champion"}), \
            patch.object(ab.logger, "warning"):
        return ab.load_router(ab.load_config(), make_model)

class Pool(unittest.TestCase):
    def test_pick_latest_with_filters(self):
        p = pool()
        self.assertEqual(p.pick(None, None, 3), [ARTICLES[i]["article_id"] for i in (44, 43, 42)])
        self.assertEqual(len(p.pick("정치", None)), 30)
        self.assertEqual(p.pick("정치", "북한", 2), [ARTICLES[i]["article_id"] for i in (9, 8)])
        self.assertEqual(p.pick("없는분류", None), [])

    def test_load_failure_keeps_old_list(self):
        calls = []

        def reader(_):
            calls.append(1)
            if len(calls) > 1:
                raise OSError("gcs down")
            return json.dumps({"articles": ARTICLES})
        p = R.CandidatePool("x", reader=reader)
        p.load()
        with self.assertRaises(OSError):
            p.load()
        self.assertEqual(len(p.pick(None, None)), 45)

    def test_pick_never_reads_gcs(self):
        """요청 경로(pick)는 메모리의 목록만 읽는다. 다시 읽기는 serving/refresh.py가 요청 밖에서 한다."""
        reader = MagicMock(return_value=json.dumps({"articles": ARTICLES}))
        p = R.CandidatePool("x", reader=reader)
        p.load()
        for _ in range(5):
            p.pick("정치", None)
        self.assertEqual(reader.call_count, 1)

    def test_default_path_next_to_registry(self):
        env = {"FEAST_REGISTRY_PATH": "gs://b/feast/registry.pb"}
        with patch.dict("os.environ", env, clear=True):
            self.assertEqual(R.default_path(), "gs://b/feast/candidates.json")
        with patch.dict("os.environ", {**env, "CANDIDATES_PATH": "/tmp/c.json"}, clear=True):
            self.assertEqual(R.default_path(), "/tmp/c.json")

    def test_pick_before_first_load_raises(self):
        p = R.CandidatePool("x", reader=lambda _: (_ for _ in ()).throw(OSError("x")))
        with self.assertRaises(OSError):
            p.load()
        with self.assertRaises(RuntimeError):
            p.pick(None, None)


class Cursor(unittest.TestCase):
    def test_round_trip_and_bad_values(self):
        self.assertEqual(R.decode_cursor(R.encode_cursor("abc", 20)), ("abc", 20))
        for bad in ("!!!", "e30", R.encode_cursor("abc", -1), "eyJsIjoxLCJvIjoyfQ"):
            with self.subTest(bad=bad), self.assertRaises(R.CursorError):
                R.decode_cursor(bad)

    def test_memory_lists_expire(self):
        clock = [0.0]
        lists = R.MemoryLists(clock=lambda: clock[0])
        lists.set("k", "v", 10)
        self.assertEqual(lists.get("k"), "v")
        clock[0] = 11
        self.assertIsNone(lists.get("k"))


class Recommend(unittest.TestCase):
    def setUp(self):
        A.app.state.ready = True
        A.app.state.store = MagicMock()
        A.app.state.model = None   # 서버는 app.state.router만 쓴다. 남은 참조가 있으면 바로 실패하게 둔다
        self.model = MagicMock(version="pctr@3")
        A.app.state.router = Router(Config("e", "s", (Arm("control", "pctr", "champion", 100),)),
                                    {"control": self.model})
        A.app.state.pool = pool()
        A.app.state.lists = R.MemoryLists()
        A.app.state.articles = None   # 기사 피처 캐시 없이 Feast로 모두 읽는 경로. 캐시 경로는 tests/test_serving_feature_cache.py
        self.fetched = []

        def fetch(store, reader_id, candidates, request_time, positions=None):
            self.fetched.append((reader_id, candidates, request_time, positions))
            return candidates
        self.model.feature_names.return_value = ["control-columns"]
        self.patches = [patch.object(A, "fetch_online", side_effect=fetch),
                        patch.object(A, "to_matrix", side_effect=lambda ids, names=None: ids)]
        self.to_matrix = [p.start() for p in self.patches][1]
        self.model.predict.side_effect = scores_by_id

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def call(self, **body):
        return A.recommend(A.RecommendRequest(reader_id="r1", **body))

    def test_pages_continue_without_duplicates(self):
        first = self.call(category="정치")
        self.assertEqual([i.position for i in first.items], list(range(1, 21)))
        self.assertEqual(first.items[0].article_id, ARTICLES[29]["article_id"])   # 점수 0.29가 1등
        self.assertEqual((first.model_version, first.ab_arm), ("pctr@3", "control"))
        second = self.call(category="정치", cursor=first.next_cursor)
        self.assertEqual([i.position for i in second.items], list(range(21, 31)))
        self.assertIsNone(second.next_cursor)
        ids = [i.article_id for i in first.items + second.items]
        self.assertEqual(len(set(ids)), 30)
        self.assertEqual(len(self.fetched), 1)          # 다음 페이지는 점수를 다시 매기지 않는다
        self.assertEqual(self.fetched[0][2].tzinfo, timezone.utc)

    def test_matrix_uses_arm_model_columns(self):
        """행렬은 독자의 arm 모델 열로 만든다. to_matrix(online)로 되돌아가면 옛 열 모델(1,545열)이 503을 낸다.

        /v1/recommend는 request_position을 넘기지 않는다(옛 열 모델은 position=1, serving/matrix.py LEGACY_FILL).
        """
        self.call(category="정치")
        self.to_matrix.assert_called_once_with(self.to_matrix.call_args.args[0], ["control-columns"])
        other = MagicMock(version="pctr_xgb@2")
        other.feature_names.return_value = ["treatment-columns"]
        other.predict.side_effect = self.model.predict.side_effect
        A.app.state.router = Router(Config("e", "s", (Arm("treatment", "pctr_xgb", "champion", 100),)),
                                    {"treatment": other})
        A.app.state.lists = R.MemoryLists()
        self.to_matrix.reset_mock()
        self.call(category="정치")
        self.to_matrix.assert_called_once_with(self.to_matrix.call_args.args[0], ["treatment-columns"])

    def test_arm_model_scores_and_next_page_keeps_first_arm(self):
        """독자의 arm 모델로 점수를 내고, 다음 페이지는 그사이 비율이 바뀌어도 첫 조회의 arm·모델을 쓴다."""
        other = MagicMock(version="pctr_xgb@2")
        other.predict.side_effect = self.model.predict.side_effect
        treatment = Router(Config("e", "s", (Arm("treatment", "pctr_xgb", "champion", 100),)), {"treatment": other})
        A.app.state.router = treatment
        first = self.call(category="정치")
        self.assertEqual((first.ab_arm, first.model_version), ("treatment", "pctr_xgb@2"))
        A.app.state.router = Router(Config("e", "s", (Arm("control", "pctr", "champion", 100),)),
                                    {"control": self.model})
        second = self.call(category="정치", cursor=first.next_cursor)
        self.assertEqual((second.ab_arm, second.model_version), ("treatment", "pctr_xgb@2"))

    def test_list_saved_before_ab_has_no_arm(self):
        """A/B 배포 전에 저장한 목록(ab_arm 키 없음)의 다음 페이지는 ab_arm=null(실험 미참여)이다.
        지금 arm(treatment)을 붙이면 옛 champion 응답이 treatment 노출로 집계된다."""
        list_id = R.save_ranking(A.app.state.lists, "r1", "정치", None, "pctr@1",
                                 [(a["article_id"], 0.5) for a in ARTICLES[:30]])
        key = R.KEY_PREFIX + list_id
        saved = json.loads(A.app.state.lists.get(key))
        del saved["ab_arm"]   # 배포 전 서버는 이 키를 쓰지 않았다
        A.app.state.lists.set(key, json.dumps(saved), R.LIST_TTL_S)
        A.app.state.router = Router(Config("e", "s", (Arm("treatment", "pctr_xgb", "champion", 100),)),
                                    {"treatment": self.model})
        second = self.call(category="정치", cursor=R.encode_cursor(list_id, 20))
        self.assertEqual((second.ab_arm, second.model_version), (None, "pctr@1"))
        self.assertEqual([i.position for i in second.items], list(range(21, 31)))

    def test_pinned_rollback_is_outside_experiment(self):
        """MODEL_URI 버전 고정 롤백 중에는 첫 조회·다음 페이지 모두 ab_arm=null이고, /v1/model에 실험 꺼짐이 보인다."""
        arms = (Arm("control", "pctr", "champion", 50), Arm("treatment", "pctr_xgb", "champion", 50))
        A.app.state.router = Router(Config("e", "s", arms), {"control": self.model, "treatment": self.model},
                                    pinned="models:/pctr/5")
        first = self.call(category="정치")
        second = self.call(category="정치", cursor=first.next_cursor)
        self.assertEqual((first.ab_arm, second.ab_arm), (None, None))
        info = A.model_version()
        self.assertEqual((info["ab_enabled"], info["pinned_model_uri"]), (False, "models:/pctr/5"))
        self.assertEqual(info["arm_models"], {"control": "models:/pctr@champion",
                                              "treatment": "models:/pctr_xgb@champion"})

    def test_first_deploy_without_treatment_model_is_outside_experiment(self):
        """첫 배포(pctr_xgb 미등록)면 treatment도 control 모델이라 실험을 끈다. 첫 조회·다음 페이지 모두 ab_arm=null."""
        A.app.state.router = first_deploy_router(self.model)
        for reader in ("r1", "r2", "r3", "r4"):
            first = A.recommend(A.RecommendRequest(reader_id=reader, category="정치"))
            second = A.recommend(A.RecommendRequest(reader_id=reader, category="정치", cursor=first.next_cursor))
            self.assertEqual((first.ab_arm, second.ab_arm, first.model_version), (None, None, "pctr@3"))
        info = A.model_version()
        self.assertEqual((info["ab_enabled"], info["fallback_arms"]), (False, ["treatment"]))

    def test_score_does_not_depend_on_candidate_order(self):
        """후보 순서가 바뀌어도 같은 기사는 같은 점수다. position 피처는 모두 SCORE_POSITION이다."""
        sent = []

        def fetch(store, reader_id, candidates, request_time, positions=None):
            sent.append((list(candidates), positions))
            return list(zip(candidates, positions))
        # 진짜 모델처럼 position이 점수에 들어간다: 0.01 + 기사 번호/100 - position/100000
        self.model.predict.side_effect = lambda rows: np.array(
            [0.01 + int(a[5:], 16) / 100 - p / 100000 for a, p in rows])
        # CandidatePool.load()가 다시 정렬하므로 pick()이 기준 순서와 역순을 직접 돌려주게 한다
        base = [a["article_id"] for a in ARTICLES[:30]]
        result = []
        with patch.object(A, "fetch_online", side_effect=fetch):
            for order in (base, base[::-1]):
                A.app.state.pool = MagicMock(pick=MagicMock(return_value=order))
                A.app.state.lists = R.MemoryLists()
                items = self.call(category="정치", size=30).items
                result.append({i.article_id: i.score for i in items})
        self.assertEqual([c for c, _ in sent], [base, base[::-1]])   # 실제로 넘긴 순서가 달랐다
        self.assertEqual(result[0], result[1])                        # 기사별 점수는 같다
        for _, positions in sent:
            self.assertEqual(set(positions), {A.SCORE_POSITION})

    def test_cache_path_scores_every_candidate_at_score_position(self):
        """기사 피처 캐시가 있으면 cached_matrix로 입력 행렬을 만든다. position은 SCORE_POSITION 하나다."""
        A.app.state.articles = cache = MagicMock()
        with patch.object(A, "cached_matrix", side_effect=lambda store, articles, reader, candidates, t, position, names: candidates) as cached:
            items = self.call(category="경제", size=5).items
        self.assertEqual([i.article_id for i in items], [ARTICLES[i]["article_id"] for i in (44, 43, 42, 41, 40)])
        store, articles, reader_id, candidates, request_time, position, names = cached.call_args.args
        self.assertEqual((store, articles, reader_id, len(candidates), position, names),
                         (A.app.state.store, cache, "r1", 15, A.SCORE_POSITION, ["control-columns"]))
        self.assertIsNotNone(request_time.tzinfo)
        self.assertEqual(self.fetched, [])   # Feast로 모두 읽는 경로는 타지 않았다

    def test_size_20_returns_20_and_next_starts_after_last_returned(self):
        """후보 45개, size=20: 20 → 20 → 5개. 커서는 실제로 돌려준 마지막 기사 다음에서 이어진다."""
        pages, cursor = [], None
        while True:
            res = self.call(size=20, cursor=cursor)
            pages.append([i.position for i in res.items])
            cursor = res.next_cursor
            if cursor is None:
                break
        self.assertEqual([len(p) for p in pages], [20, 20, 5])
        self.assertEqual(sum(pages, []), list(range(1, 46)))   # 21~40번이 빠지지 않는다

    def test_size_and_exact_end(self):
        first = self.call(category="경제", size=15)
        self.assertEqual(len(first.items), 15)
        self.assertIsNone(first.next_cursor)

    def test_no_candidates_is_empty_200(self):
        out = self.call(category="없는분류")
        self.assertEqual((out.items, out.next_cursor), ([], None))
        self.assertEqual(self.fetched, [])

    def test_cursor_errors_are_400(self):
        first = self.call(category="정치")
        cases = {"다른 분류": dict(category="경제", cursor=first.next_cursor),
                 "깨진 값": dict(category="정치", cursor="!!"),
                 "없는 목록": dict(category="정치", cursor=R.encode_cursor("gone", 20)),
                 "목록 밖": dict(category="정치", cursor=R.encode_cursor(R.decode_cursor(first.next_cursor)[0], 99))}
        for name, body in cases.items():
            with self.subTest(name):
                response = self.call(**body)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(json.loads(response.body)["field"], "body.cursor")

    def test_failures_are_fixed_503(self):
        self.model.predict.side_effect = lambda ids: np.full(len(ids), np.nan)
        with self.assertLogs("uvicorn.error", "ERROR"), self.assertRaises(HTTPException) as caught:
            self.call()
        self.assertEqual((caught.exception.status_code, caught.exception.detail), (503, "inference failed"))
        A.app.state.ready = False
        with self.assertRaises(HTTPException) as caught:
            self.call()
        self.assertEqual(caught.exception.detail, "not ready")

    def test_candidates_not_loaded_is_503(self):
        A.app.state.pool = R.CandidatePool("x", reader=MagicMock())
        with self.assertLogs("uvicorn.error", "ERROR"), self.assertRaises(HTTPException) as caught:
            self.call()
        self.assertEqual((caught.exception.status_code, caught.exception.detail), (503, "inference failed"))
        A.app.state.pool.reader.assert_not_called()   # 요청이 GCS를 다시 읽지 않는다

    def test_request_validation(self):
        for body in ({"size": 0}, {"size": 51}, {"category": ""}, {"cursor": ""}):
            with self.subTest(body=body), self.assertRaises(ValidationError):
                A.RecommendRequest(reader_id="r1", **body)
        with self.assertRaises(ValidationError):
            A.RecommendRequest(reader_id="")

    def test_examples_match_schema(self):
        for item in examples.RECOMMEND_REQUESTS.values():
            A.RecommendRequest(**item["value"])
        for item in examples.RECOMMEND_RESPONSES.values():
            A.RecommendResponse(**item["value"])
        for item in examples.RECOMMEND_BAD_REQUESTS.values():
            A.BadRequest(**item["value"])


class Export(unittest.TestCase):
    def test_path_is_next_to_registry_with_any_name(self):
        """registry 이름이 registry.pb가 아니어도 registry를 덮어쓰지 않고, 추천 서버와 같은 경로를 쓴다."""
        for registry in ("gs://b/feast/registry.pb", "gs://b/feast/prod_registry.db", "gs://b/feast/registry"):
            env = {"FEAST_REGISTRY_PATH": registry}
            path = candidates_path(env)
            self.assertEqual(path, "gs://b/feast/candidates.json")
            self.assertNotEqual(path, registry)
            with patch.dict("os.environ", env, clear=True):
                self.assertEqual(path, R.default_path())

    def test_path_equal_to_registry_stops(self):
        env = {"FEAST_REGISTRY_PATH": "gs://b/feast/registry.pb", "CANDIDATES_PATH": "gs://b/feast/registry.pb"}
        with self.assertRaises(SystemExit):
            candidates_path(env)


    def test_payload_is_utc(self):
        kst = datetime.fromisoformat("2026-11-26T09:00:00+09:00")
        out = to_payload([{"article_id": "news-1", "category": "정치", "subcategory": None, "published_at": kst}], kst)
        self.assertEqual(out["articles"][0]["published_at"], "2026-11-26T00:00:00+00:00")
        self.assertEqual(out["generated_at"], "2026-11-26T00:00:00+00:00")


if __name__ == "__main__":
    unittest.main()
