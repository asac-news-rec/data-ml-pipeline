"""[운영] task가 최종 실패하면 Slack Incoming Webhook으로 알린다. DAG 파일이 아니라 DAG가 import하는 모듈이다.

쓰는 법: DAG default_args에 {"on_failure_callback": slack_alert.notify_failure}를 넣는다.
재시도가 남아 있을 때는 부르지 않는다(Airflow가 on_retry_callback을 부른다). 마지막 시도가 실패할 때만 한 번 보낸다.

Airflow Variable:
  slack_webhook_url  Slack Incoming Webhook 주소(https://hooks.slack.com/services/...).
                     없거나 비어 있으면 아무것도 보내지 않고 넘어간다.
apache-airflow-providers-slack 대신 표준 라이브러리 urllib로 보낸다(DAG 의존성을 늘리지 않는다).
알림이 실패해도 예외를 밖으로 내지 않는다. 알림 때문에 task 상태가 바뀌면 안 된다.
예외 원문은 보내지 않는다. KubernetesPodOperator 예외에는 Pod 이름·설정이 들어가고, Pod 안의 실패 이유
(예: 데이터 품질 실패)는 들어가지 않는다. Slack에는 고정 요약과 로그 주소만 보내고, 이유는 로그에서 본다.
"""
import json
import urllib.request

from airflow.models import Variable

VARIABLE = "slack_webhook_url"
TIMEOUT_S = 10


def message(context) -> str:
    """Slack에 보낼 글. dag·task·run·시도 횟수·로그 주소만 넣는다. context["exception"]은 읽지 않는다."""
    ti = context.get("ti") or context.get("task_instance")
    dag_id = getattr(ti, "dag_id", None) or getattr(context.get("dag"), "dag_id", "?")
    task_id = getattr(ti, "task_id", "?")
    run_id = getattr(ti, "run_id", None) or getattr(context.get("dag_run"), "run_id", "?")
    lines = [f":red_circle: Airflow task 실패: *{dag_id}.{task_id}*",
             f"run: `{run_id}`, 시도: {getattr(ti, 'try_number', '?')}"]
    log_url = getattr(ti, "log_url", None)
    lines.append(f"이유는 로그에서 확인: {log_url}" if log_url else "이유는 Airflow task 로그에서 확인")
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
