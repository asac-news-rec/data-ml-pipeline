"""추론 서버 응답: 오류 문구, 중복 후보, top_k, OpenAPI 예시가 스키마에 맞는지."""
import asyncio
import json
import unittest
from unittest.mock import MagicMock, patch

try:
    import numpy as np
    import pandas as pd
    from fastapi import HTTPException
    from pydantic import ValidationError
    from serving import app as A
    from serving import examples
    from serving.ab import Arm, Config, Router
except ImportError as exc:
    raise unittest.SkipTest(f"serving 묶음이 없다: {exc}")

IDS = [f"news-{i:032x}" for i in range(3)]


def request(**changes) -> A.RankRequest:
    body = {"request_id": "r", "reader_id": "u", "candidates": IDS,
            "context": {"request_time": "2026-11-25T10:00:00+09:00"}}
    return A.RankRequest(**{**body, **changes})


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

class RankApi(unittest.TestCase):
    def setUp(self):
        A.app.state.ready = True
        A.app.state.store = MagicMock()
        A.app.state.model = None   # 서버는 app.state.router만 쓴다. 남은 참조가 있으면 바로 실패하게 둔다
        self.model = MagicMock(version="v")
        A.app.state.router = Router(Config("e", "s", (Arm("control", "pctr", "champion", 100),)),
                                    {"control": self.model})

    def test_duplicate_and_top_k_rejected(self):
        for changes in ({"candidates": [IDS[0], IDS[0]]}, {"top_k": 0}, {"candidates": []}):
            with self.assertRaises(ValidationError):
                request(**changes)
        response = A.rank(request(top_k=4))
        self.assertEqual(response.status_code, 400)
        self.assertEqual(json.loads(response.body)["field"], "body.top_k")

    def test_errors_do_not_leak_details(self):
        with patch.object(A, "fetch_online", side_effect=RuntimeError("valkey.secret:6379")), \
                self.assertLogs("uvicorn.error", "ERROR") as logs, self.assertRaises(HTTPException) as caught:
            A.rank(request())
        self.assertEqual((caught.exception.status_code, caught.exception.detail), (503, "inference failed"))
        self.assertIn("valkey.secret", "".join(logs.output))

    def test_startup_failure_exits(self):
        async def start():
            async with A.lifespan(A.app):
                pass
        with patch.object(A, "load_store", side_effect=RuntimeError("gs://secret")), \
                self.assertLogs("uvicorn.error", "ERROR"), self.assertRaises(RuntimeError):
            asyncio.run(start())
        A.app.state.ready = False
        with self.assertRaises(HTTPException) as caught:
            A.readyz()
        self.assertEqual(caught.exception.detail, "not ready")

    def test_rank_order_and_defaulted(self):
        online = pd.DataFrame({"u_emb": [None] * 3, "a_emb": [[0.0] * 768, [0.0] * 768, None]})
        self.model.predict.return_value = np.array([0.1, 0.3, 0.2])
        with patch.object(A, "fetch_online", return_value=online), patch.object(A, "to_matrix"):
            out = A.rank(request(candidates=IDS + ["wrong"]))
        self.assertEqual([i.article_id for i in out.ranked], [IDS[1], IDS[2], IDS[0]])
        self.assertEqual({i.article_id: i.reason for i in out.defaulted}[IDS[2]], "ARTICLE_FEATURES_NOT_FOUND")
        self.assertEqual([i.reason for i in out.unscored], ["UNKNOWN_ARTICLE"])

    def test_pinned_rollback_rank_has_no_arm(self):
        A.app.state.router = Router(Config("e", "s", (Arm("control", "pctr", "champion", 100),)),
                                    {"control": self.model}, pinned="models:/pctr/5")
        online = pd.DataFrame({"u_emb": [None] * 3, "a_emb": [None] * 3})
        self.model.predict.return_value = np.array([0.1, 0.3, 0.2])
        with patch.object(A, "fetch_online", return_value=online), patch.object(A, "to_matrix"):
            self.assertIsNone(A.rank(request()).ab_arm)

    def test_first_deploy_rank_has_no_arm(self):
        """첫 배포(pctr_xgb 미등록)면 /v1/rank 응답 ab_arm도 null이다."""
        A.app.state.router = first_deploy_router(self.model)
        online = pd.DataFrame({"u_emb": [None] * 3, "a_emb": [None] * 3})
        self.model.predict.return_value = np.array([0.1, 0.3, 0.2])
        with patch.object(A, "fetch_online", return_value=online), patch.object(A, "to_matrix"):
            for reader in ("r1", "r2", "r3", "r4"):
                self.assertIsNone(A.rank(request(reader_id=reader)).ab_arm)

    def test_rank_passes_model_columns_and_request_position(self):
        """/v1/rank는 arm 모델의 열과 request_position=True를 넘긴다(옛 열 모델은 요청 순번을 position으로 받는다)."""
        online = pd.DataFrame({"u_emb": [None] * 3, "a_emb": [None] * 3})
        self.model.feature_names.return_value = ["model-columns"]
        self.model.predict.return_value = np.array([0.1, 0.3, 0.2])
        with patch.object(A, "fetch_online", return_value=online), patch.object(A, "to_matrix") as to_matrix:
            A.rank(request())
        to_matrix.assert_called_once_with(online, ["model-columns"], request_position=True)

    def test_bad_scores_are_fixed_503(self):
        bad = ([0.1, float("nan"), 0.2], [0.1, float("inf"), 0.2], [0.1, 1.2, 0.2], [-0.1, 0.1, 0.2],
               [0.1, 0.2], [0.1, 0.2, 0.3, 0.4], [[0.1], [0.2], [0.3]], None)
        for scores in bad:
            self.model.predict.return_value = scores if scores is None else np.array(scores)
            with self.subTest(scores=scores), patch.object(A, "fetch_online"), patch.object(A, "to_matrix"), \
                    self.assertLogs("uvicorn.error", "ERROR"), self.assertRaises(HTTPException) as caught:
                A.rank(request())
            self.assertEqual((caught.exception.status_code, caught.exception.detail), (503, "inference failed"))

    def test_boundary_scores_are_allowed(self):
        online = pd.DataFrame({"u_emb": [None] * 3, "a_emb": [None] * 3})
        self.model.predict.return_value = np.array([0.0, 1.0, 0.5])
        with patch.object(A, "fetch_online", return_value=online), patch.object(A, "to_matrix"):
            self.assertEqual([i.pctr for i in A.rank(request()).ranked], [1.0, 0.5, 0.0])

    def test_openapi_examples_match_schema(self):
        for item in examples.REQUESTS.values():
            A.RankRequest(**item["value"])
        for item in examples.RESPONSES.values():
            A.RankResponse(**item["value"])
        for item in examples.BAD_REQUESTS.values():
            A.BadRequest(**item["value"])
        for item in examples.UNAVAILABLE.values():
            A.Unavailable(**item["value"])


class LegacyPositionInput(unittest.TestCase):
    """옛 열 모델(position을 넣어 학습)이 API마다 받는 position 값. 진짜 serving/matrix.py to_matrix를 거친다.

    추론 서버 이미지만 바꿨을 때 같은 옛 모델의 점수가 바뀌지 않아야 한다(#72 리뷰).
    - /v1/rank: 이전처럼 요청 후보 순번(1, 2, 3 …)
    - /v1/recommend: 이전처럼 모든 후보 1(SCORE_POSITION)
    지금 열 모델은 두 API 모두 position 열이 없다.
    """

    def setUp(self):
        from serving import recommend as R
        from serving.matrix import HEAD, feature_names
        self.current = feature_names()
        self.legacy = ["position"] + self.current
        self.head = HEAD
        A.app.state.ready = True
        A.app.state.store = MagicMock()
        A.app.state.lists = R.MemoryLists()
        self.ids = [f"news-{i:032x}" for i in range(5)]
        A.app.state.pool = MagicMock(pick=MagicMock(return_value=self.ids))

    def model(self, names, version):
        seen = []
        model = MagicMock(version=version, legacy=names[0] == "position")
        model.feature_names.return_value = names

        def predict(matrix):
            seen.append(matrix)
            return np.linspace(0.1, 0.5, len(matrix))
        model.predict.side_effect = predict
        return model, seen

    def fetch(self, store, reader_id, candidates, request_time, positions=None):
        """serving/features.py fetch_online처럼 Feast 열과 요청 값 position을 붙여 돌려준다."""
        n = len(candidates)
        online = pd.DataFrame({c: np.arange(n, dtype=float) + 10 for c in self.head})
        online["u_emb"] = [None] * n
        online["a_emb"] = [np.full(768, 0.5, dtype=np.float32)] * n
        online["position"] = positions
        return online

    def route(self, **models):
        arms = tuple(Arm(name, "pctr", "champion", 100 // len(models)) for name in models)
        A.app.state.router = Router(Config("e", "s", arms), models)

    def reader_of(self, arm):
        return next(r for r in (f"r{i}" for i in range(200)) if A.app.state.router.pick(r)[0] == arm)

    def test_rank_keeps_request_order_for_legacy_model(self):
        model, seen = self.model(self.legacy, "pctr@7")
        self.route(control=model)
        with patch.object(A, "fetch_online", side_effect=self.fetch):
            A.rank(request(candidates=self.ids[:2] + ["wrong"] + self.ids[2:]))
        self.assertEqual(seen[0].shape, (5, len(self.legacy)))
        # 형식이 틀린 3번째 후보는 빠지지만 순번은 요청 자리 그대로다(이 PR 전과 같다).
        np.testing.assert_array_equal(seen[0][:, 0], [1, 2, 4, 5, 6])
        np.testing.assert_array_equal(seen[0][:, 1], np.arange(5) + 10)   # 다음 열은 지금 열 그대로

    def test_recommend_fills_one_for_legacy_model(self):
        model, seen = self.model(self.legacy, "pctr@7")
        self.route(control=model)
        with patch.object(A, "fetch_online", side_effect=self.fetch):
            A.recommend(A.RecommendRequest(reader_id="r1", category="정치"))
        self.assertEqual(seen[0].shape, (5, len(self.legacy)))
        np.testing.assert_array_equal(seen[0][:, 0], np.ones(5))

    def test_current_model_has_no_position_column_in_both_apis(self):
        model, seen = self.model(self.current, "pctr@9")
        self.route(control=model)
        with patch.object(A, "fetch_online", side_effect=self.fetch):
            A.rank(request(candidates=self.ids))
            A.recommend(A.RecommendRequest(reader_id="r1", category="정치"))
        for matrix in seen:
            self.assertEqual(matrix.shape, (5, len(self.current)))
            np.testing.assert_array_equal(matrix[:, 0], np.arange(5) + 10)
        np.testing.assert_array_equal(seen[0], seen[1])   # 순번을 쓰지 않으므로 두 API 입력이 같다

    def test_mixed_arms_each_get_their_own_columns_and_experiment_stays_on(self):
        """control은 옛 열, treatment는 지금 열이어도 실험은 켜져 있고 arm마다 그 모델의 열을 받는다."""
        old, old_seen = self.model(self.legacy, "pctr@7")
        new, new_seen = self.model(self.current, "pctr_xgb@4")
        self.route(control=old, treatment=new)
        with patch.object(A, "fetch_online", side_effect=self.fetch):
            for arm in ("control", "treatment"):
                out = A.recommend(A.RecommendRequest(reader_id=self.reader_of(arm), category="정치"))
                self.assertEqual(out.ab_arm, arm)
        self.assertEqual(old_seen[0].shape[1], len(self.legacy))
        self.assertEqual(new_seen[0].shape[1], len(self.current))
        np.testing.assert_array_equal(old_seen[0][:, 1:], new_seen[0])
        info = A.model_version()
        self.assertEqual((info["ab_enabled"], info["legacy_position_arms"]), (True, ["control"]))


if __name__ == "__main__":
    unittest.main()
