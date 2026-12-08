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

    def test_posts_message_with_task_and_error(self):
        with variables(" https://hooks.slack.test/x "), patch.object(S, "post") as post:
            S.notify_failure(context("training set이 품질 기준을 벗어나 학습하지 않는다"))
        url, text = post.call_args.args
        self.assertEqual(url, "https://hooks.slack.test/x")
        self.assertIn("train_pctr.train_pctr", text)
        self.assertIn("시도: 3", text)
        self.assertIn("품질 기준", text)
        self.assertIn("http://airflow/log", text)

    def test_send_or_variable_errors_never_raise(self):
        with variables("https://hooks.slack.test/x"), patch.object(S, "post", side_effect=OSError("down")):
            S.notify_failure(context())
        with patch.object(S.Variable, "get", side_effect=RuntimeError("no db")), patch.object(S, "post") as post:
            S.notify_failure(context())
        post.assert_not_called()

    def test_long_error_is_cut(self):
        text = S.message(context("x" * 2000))
        self.assertLess(len(text), S.MAX_ERROR_CHARS + 300)
        self.assertNotIn("오류", S.message(context(None)))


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
