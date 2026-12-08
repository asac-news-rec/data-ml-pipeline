"""[운영] task가 최종 실패하면 Slack Incoming Webhook으로 알린다. DAG 파일이 아니라 DAG가 import하는 모듈이다.

쓰는 법: DAG default_args에 {"on_failure_callback": slack_alert.notify_failure}를 넣는다.
재시도가 남아 있을 때는 부르지 않는다(Airflow가 on_retry_callback을 부른다). 마지막 시도가 실패할 때만 한 번 보낸다.

Airflow Variable:
  slack_webhook_url  Slack Incoming Webhook 주소(https://hooks.slack.com/services/...).
                     없거나 비어 있으면 아무것도 보내지 않고 넘어간다.
apache-airflow-providers-slack 대신 표준 라이브러리 urllib로 보낸다(DAG 의존성을 늘리지 않는다).
알림이 실패해도 예외를 밖으로 내지 않는다. 알림 때문에 task 상태가 바뀌면 안 된다.
"""
import json
import urllib.request

from airflow.models import Variable

VARIABLE = "slack_webhook_url"
TIMEOUT_S = 10
MAX_ERROR_CHARS = 500


def message(context) -> str:
    """Slack에 보낼 글. dag·task·run·시도 횟수·예외 첫 부분·로그 주소."""
    ti = context.get("ti") or context.get("task_instance")
    dag_id = getattr(ti, "dag_id", None) or getattr(context.get("dag"), "dag_id", "?")
    task_id = getattr(ti, "task_id", "?")
    run_id = getattr(ti, "run_id", None) or getattr(context.get("dag_run"), "run_id", "?")
    error = str(context.get("exception") or "").strip()
    if len(error) > MAX_ERROR_CHARS:
        error = error[:MAX_ERROR_CHARS] + "…"
    lines = [f":red_circle: Airflow task 실패: *{dag_id}.{task_id}*",
             f"run: `{run_id}`, 시도: {getattr(ti, 'try_number', '?')}"]
    if error:
        lines.append(f"오류: ```{error}```")
    log_url = getattr(ti, "log_url", None)
    if log_url:
        lines.append(f"로그: {log_url}")
    return "\n".join(lines)


def post(url: str, text: str) -> None:
    request = urllib.request.Request(url, data=json.dumps({"text": text}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        response.read()


def notify_failure(context) -> None:
    """on_failure_callback. Variable이 없으면 조용히 건너뛰고, 보내다 실패해도 로그만 남긴다."""
    try:
        url = (Variable.get(VARIABLE, default_var=None) or "").strip()
    except Exception as exc:   # Variable 조회 실패도 task 결과를 바꾸지 않는다
        print(f"Slack 알림 건너뜀: Variable {VARIABLE} 조회 실패 ({type(exc).__name__})")
        return
    if not url:
        print(f"Slack 알림 건너뜀: Variable {VARIABLE}가 없다")
        return
    try:
        post(url, message(context))
        print("Slack 실패 알림을 보냈다")
    except Exception as exc:   # 주소는 비밀이라 로그에 남기지 않는다
        print(f"Slack 알림 실패: {type(exc).__name__}")
