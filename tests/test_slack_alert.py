"""slack_alert: task 실패를 Slack webhook으로 알리고, 설정이 없거나 보내기가 실패해도 task에 영향이 없다."""
import http.server
import importlib.util
import json
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import airflow  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest(f"airflow가 없다: {exc}")

spec = importlib.util.spec_from_file_location(
    "slack_alert", Path(__file__).resolve().parents[1] / "dags" / "slack_alert.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def context(error="BOOM"):
    ti = SimpleNamespace(dag_id="train_pctr", task_id="train_pctr", run_id="scheduled__2026-12-07T17:30:00+00:00",
                         try_number=3, log_url="http://airflow/log")
    return {"ti": ti, "exception": RuntimeError(error) if error else None}


def variables(value):
    return patch.object(S.Variable, "get", side_effect=lambda key, default_var=None: value)


class Notify(unittest.TestCase):
    def test_without_variable_does_not_post(self):
        for value in (None, "", "  "):
            with variables(value), patch.object(S, "post") as post:
                S.notify_failure(context())
            post.assert_not_called()

    def test_posts_fixed_summary_with_log_link(self):
        with variables(" https://hooks.slack.test/x "), patch.object(S, "post") as post:
            S.notify_failure(context())
        url, text = post.call_args.args
        self.assertEqual(url, "https://hooks.slack.test/x")
        self.assertIn("train_pctr.train_pctr", text)
        self.assertIn("scheduled__2026-12-07T17:30:00+00:00", text)
        self.assertIn("시도: 3", text)
        self.assertIn("http://airflow/log", text)

    def test_exception_text_is_never_sent(self):
        """KPO 예외(Pod 이름·V1Pod 설정)와 품질 실패 문구 모두 Slack 글에 들어가지 않는다."""
        kpo = ("Pod train-pctr-abc123 returned a failure.\nremote_pod: {'spec': {'containers': [{'env': "
               "[{'name': 'MLFLOW_TRACKING_URI', 'value': 'http://mlflow.mlflow.svc:5000'}]}]}}")
        for error in (kpo, "training set이 품질 기준을 벗어나 학습하지 않는다: readers 80 < 최소 100"):
            with variables("https://hooks.slack.test/x"), patch.object(S, "post") as post:
                S.notify_failure(context(error))
            text = post.call_args.args[1]
            for secret in ("train-pctr-abc123", "remote_pod", "MLFLOW_TRACKING_URI", "mlflow.mlflow.svc",
                           "readers 80", "품질 기준"):
                self.assertNotIn(secret, text)
            self.assertEqual(text, S.message(context(None)))   # 예외가 있든 없든 글이 같다

    def test_send_or_variable_errors_never_raise(self):
        with variables("https://hooks.slack.test/x"), patch.object(S, "post", side_effect=OSError("down")):
            S.notify_failure(context())
        with patch.object(S.Variable, "get", side_effect=RuntimeError("no db")), patch.object(S, "post") as post:
            S.notify_failure(context())
        post.assert_not_called()

    def test_message_without_log_url_still_points_to_logs(self):
        ctx = context()
        ctx["ti"].log_url = None
        self.assertIn("로그에서 확인", S.message(ctx))


class Post(unittest.TestCase):
    def test_posts_slack_json_over_http(self):
        """표준 라이브러리 urllib로 Slack Incoming Webhook 형식({"text": ...})을 보낸다."""
        received = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                received.update(json.loads(body), content_type=self.headers["Content-Type"])
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.handle_request, daemon=True).start()
        try:
            S.post(f"http://127.0.0.1:{server.server_port}/hook", "안녕")
        finally:
            server.server_close()
        self.assertEqual(received, {"text": "안녕", "content_type": "application/json"})


if __name__ == "__main__":
    unittest.main()
