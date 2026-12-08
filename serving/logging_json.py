"""추론 서버 로그를 한 줄 JSON으로 stdout에 쓴다.

여러 줄 traceback이 stdout에서 줄마다 다른 로그로 쪼개지지 않게 한 레코드를 한 줄로 쓴다.
key 이름은 Cloud Logging 수집기(GKE)가 읽는 이름을 쓴다.

- time: LogEntry.timestamp가 된다. RFC 3339 문자열이다. timestamp key는 seconds·nanos 객체만 읽으므로 쓰지 않는다.
- severity: LogEntry.severity가 된다. DEBUG·INFO·WARNING·ERROR·CRITICAL이다.
- message: Logs Explorer에 보이는 본문이다.
- stack_trace: 예외 traceback 문자열이다. Error Reporting이 stack_trace → exception → message 순서로 읽는다.

backend(asac-news-rec/backend app/observability.py)의 severity·time·service·request_id·method·path·status_code와
key 이름을 맞춘다.
"""
import json
import logging
import sys
from datetime import datetime, timezone

SERVICE = "inference"
# uvicorn CLI가 서버를 띄우기 전에 붙인 handler를 갈아 끼울 로거
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
# logging.LogRecord가 원래 가진 속성. 이 밖의 속성(extra=...)만 JSON field로 옮긴다.
# color_message는 uvicorn이 터미널 색 코드를 넣어 붙이는 extra라 뺀다.
_RECORD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName", "color_message"}
_SEVERITY = {"WARN": "WARNING", "FATAL": "CRITICAL"}


class JsonFormatter(logging.Formatter):
    """LogRecord 하나를 JSON 한 줄로 바꾼다. 줄바꿈은 JSON 문자열 안에서 \\n으로 바뀐다."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "severity": _SEVERITY.get(record.levelname, record.levelname),
            "message": record.getMessage(),
            "logger": record.name,
            "service": SERVICE,
        }
        if record.name == "uvicorn.access" and isinstance(record.args, tuple) and len(record.args) == 5:
            # uvicorn.protocols.http의 access 로그 args: (client_addr, method, full_path, http_version, status_code)
            client, method, path, _version, status = record.args
            entry.update(client=client, method=method, path=path, status_code=status)
        for key, value in vars(record).items():
            if key not in _RECORD_ATTRS and key not in entry:
                entry[key] = value
        if record.exc_info:
            entry["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
            entry["stack_trace"] = self.formatException(record.exc_info)
        elif record.exc_text:
            entry["stack_trace"] = record.exc_text
        if record.stack_info:
            entry["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(entry, ensure_ascii=False, default=str, separators=(",", ":"))


def configure_logging(level: int = logging.INFO, stream=None) -> logging.Handler:
    """root와 uvicorn 로거를 JSON stdout handler 하나로 바꾼다. 여러 번 불러도 handler가 늘지 않는다."""
    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in UVICORN_LOGGERS:
        logger = logging.getLogger(name)
        # uvicorn LOGGING_CONFIG는 uvicorn·uvicorn.access에 handler를 달고 propagate=False로 둔다.
        # handler를 비우고 root로 올려 보내 한 handler만 쓰게 한다.
        logger.handlers = []
        logger.propagate = True
    return handler
