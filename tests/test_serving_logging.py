"""추론 서버 JSON 로그: 한 줄인지, Cloud Logging key(time·severity·message)와 traceback이 들어가는지."""
import contextlib
import io
import json
import logging
import subprocess
import sys
import unittest
from datetime import datetime
from pathlib import Path

from serving.logging_json import JsonFormatter


def make_record(name="serving", level=logging.INFO, msg="안녕", args=(), exc_info=None, **extra):
    record = logging.LogRecord(name, level, __file__, 1, msg, args, exc_info)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


class Formatter(unittest.TestCase):
    def test_fields_are_cloud_logging_keys(self):
        line = JsonFormatter().format(make_record(level=logging.WARNING, msg="후보 %d개", args=(3,)))
        entry = json.loads(line)
        self.assertEqual(entry["severity"], "WARNING")
        self.assertEqual(entry["message"], "후보 3개")
        self.assertEqual(entry["logger"], "serving")
        self.assertEqual(entry["service"], "inference")
        # time은 UTC RFC 3339 문자열이다. timestamp key는 Cloud Logging이 객체로만 읽어 쓰지 않는다.
        self.assertEqual(datetime.fromisoformat(entry["time"]).utcoffset().total_seconds(), 0)
        self.assertNotIn("timestamp", entry)

    def test_exception_is_one_line_with_stack_trace(self):
        try:
            raise ValueError("첫 줄\n둘째 줄")
        except ValueError:
            import sys
            record = make_record(level=logging.ERROR, msg="추론 실패 request_id=%s", args=("r1",),
                                 exc_info=sys.exc_info())
        line = JsonFormatter().format(record)
        self.assertNotIn("\n", line)
        entry = json.loads(line)
        self.assertEqual(entry["severity"], "ERROR")
        self.assertEqual(entry["message"], "추론 실패 request_id=r1")
        self.assertEqual(entry["error_type"], "ValueError")
        self.assertTrue(entry["stack_trace"].startswith("Traceback (most recent call last):"))
        self.assertIn("ValueError: 첫 줄\n둘째 줄", entry["stack_trace"])

    def test_uvicorn_access_args_become_fields(self):
        record = make_record(name="uvicorn.access", msg='%s - "%s %s HTTP/%s" %d',
                             args=("10.0.0.1:5000", "POST", "/v1/recommend", "1.1", 200))
        entry = json.loads(JsonFormatter().format(record))
        self.assertEqual(entry["message"], '10.0.0.1:5000 - "POST /v1/recommend HTTP/1.1" 200')
        self.assertEqual((entry["method"], entry["path"], entry["status_code"]), ("POST", "/v1/recommend", 200))

    def test_extra_fields_are_kept(self):
        entry = json.loads(JsonFormatter().format(make_record(request_id="r9", reader_id=object())))
        self.assertEqual(entry["request_id"], "r9")
        self.assertIsInstance(entry["reader_id"], str)  # JSON으로 못 바꾸는 값은 문자열로 쓴다
        entry = json.loads(JsonFormatter().format(make_record(color_message="\x1b[36m1\x1b[0m")))
        self.assertNotIn("color_message", entry)


LOG_CONFIG = Path(__file__).resolve().parents[1] / "serving" / "log_config.json"
SAVED_LOGGERS = ("", "uvicorn", "uvicorn.error", "uvicorn.access", "uvicorn.asgi", "feast", "mlflow", "google")


class LogConfig(unittest.TestCase):
    """serving/Dockerfile CMD처럼 uvicorn --log-config serving/log_config.json으로 띄운 경우."""

    def setUp(self):
        try:
            from uvicorn.config import Config
        except ImportError:
            self.skipTest("uvicorn이 없다")
        self.Config = Config
        self.saved = {name: (logging.getLogger(name).handlers[:], logging.getLogger(name).propagate,
                             logging.getLogger(name).level) for name in SAVED_LOGGERS}

    def tearDown(self):
        for name, (handlers, propagate, level) in self.saved.items():
            logger = logging.getLogger(name)
            logger.handlers, logger.propagate, logger.level = handlers, propagate, level

    def start(self, **options) -> io.StringIO:
        """uvicorn CLI가 하는 대로 Config를 만든다. Config.__init__이 log_config dictConfig → --no-access-log 순서로 적용한다."""
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):  # handler의 ext://sys.stdout이 이 stream이 된다
            self.Config("serving.app:app", log_config=str(LOG_CONFIG), **options)
        return stream

    def test_uvicorn_logs_are_json_lines(self):
        stream = self.start()
        logging.getLogger("uvicorn.error").info("Started server process [%d]", 1)
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "c", "GET", "/healthz", "1.1", 200)
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("추론 서버 준비 실패")
        entries = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([e["logger"] for e in entries], ["uvicorn.error", "uvicorn.access", "uvicorn.error"])
        self.assertEqual(entries[1]["path"], "/healthz")
        self.assertIn("RuntimeError: boom", entries[2]["stack_trace"])
        self.assertEqual(len(logging.getLogger().handlers), 1)
        self.assertFalse(logging.getLogger("uvicorn.access").handlers)

    def test_no_access_log_is_kept(self):
        # --no-access-log: uvicorn이 dictConfig 뒤에 uvicorn.access handler를 비우고 propagate=False로 둔다
        stream = self.start(access_log=False)
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "c", "GET", "/healthz", "1.1", 200)
        self.assertEqual(stream.getvalue(), "")
        logging.getLogger("uvicorn.error").info("Started server process [%d]", 1)
        self.assertEqual(len(stream.getvalue().splitlines()), 1)

    def test_noisy_library_info_is_dropped(self):
        stream = self.start()
        for name in ("feast.infra.registry.registry", "mlflow.store.artifact.artifact_repo", "google.auth.transport.requests"):
            logging.getLogger(name).info("Registry cache expired, so refreshing")
        self.assertEqual(stream.getvalue(), "")
        logging.getLogger("feast.infra.registry.registry").warning("registry 읽기 실패")
        self.assertEqual(json.loads(stream.getvalue())["severity"], "WARNING")


class ImportHasNoSideEffect(unittest.TestCase):
    def test_import_app_keeps_root_logging(self):
        try:
            import fastapi, feast  # noqa: F401
        except ImportError:
            self.skipTest("serving 의존성이 없다")
        # 이미 import된 모듈의 영향을 받지 않게 새 프로세스에서 import 전후 root 설정을 비교한다
        code = (
            "import logging, sys\n"
            "logging.basicConfig(level=logging.ERROR, stream=sys.stderr)\n"
            "root = logging.getLogger()\n"
            "before = (root.level, list(root.handlers))\n"
            "access = logging.getLogger('uvicorn.access')\n"
            "access.propagate = False\n"
            "import serving.app\n"
            "assert (root.level, list(root.handlers)) == before, (before, root.level, root.handlers)\n"
            "assert access.propagate is False and not access.handlers\n"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=LOG_CONFIG.parents[1],
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
