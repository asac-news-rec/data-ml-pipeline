"""추론 서버 JSON 로그: 한 줄인지, Cloud Logging key(time·severity·message)와 traceback이 들어가는지."""
import io
import json
import logging
import logging.config
import unittest
from datetime import datetime

from serving.logging_json import UVICORN_LOGGERS, JsonFormatter, configure_logging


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


class Configure(unittest.TestCase):
    def setUp(self):
        self.saved = {name: (logging.getLogger(name).handlers[:], logging.getLogger(name).propagate,
                             logging.getLogger(name).level) for name in ("", *UVICORN_LOGGERS)}

    def tearDown(self):
        for name, (handlers, propagate, level) in self.saved.items():
            logger = logging.getLogger(name)
            logger.handlers, logger.propagate, logger.level = handlers, propagate, level

    def test_replaces_uvicorn_handlers(self):
        try:
            from uvicorn.config import LOGGING_CONFIG
        except ImportError:
            self.skipTest("uvicorn이 없다")
        # uvicorn CLI가 서버를 띄우기 전에 하는 설정과 같다
        logging.config.dictConfig(LOGGING_CONFIG)
        stream = io.StringIO()
        configure_logging(stream=stream)
        configure_logging(stream=stream)  # 두 번 불러도 한 줄씩만 쓴다
        logging.getLogger("uvicorn.error").info("Started server process [%d]", 1)
        logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "c", "GET", "/healthz", "1.1", 200)
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            logging.getLogger("uvicorn.error").exception("추론 서버 준비 실패")
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        entries = [json.loads(line) for line in lines]
        self.assertEqual([e["logger"] for e in entries], ["uvicorn.error", "uvicorn.access", "uvicorn.error"])
        self.assertEqual(entries[1]["path"], "/healthz")
        self.assertIn("RuntimeError: boom", entries[2]["stack_trace"])
        self.assertEqual(len(logging.getLogger().handlers), 1)
        self.assertFalse(logging.getLogger("uvicorn.access").handlers)


if __name__ == "__main__":
    unittest.main()
