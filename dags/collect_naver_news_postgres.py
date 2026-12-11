"""무작위 대기 후 네이버 뉴스를 수집하고 PostgreSQL에 적재합니다."""

from datetime import timedelta

from airflow.providers.standard.sensors.date_time import DateTimeSensorAsync
from airflow.sdk import DAG, task
from airflow.timetables.trigger import DeltaTriggerTimetable
from kubernetes.client import models as k8s
import pendulum


with DAG(
    dag_id="collect_naver_news_postgres",
    description="30분 이상 무작위 대기·네이버 원문 수집·AI 보강·PostgreSQL 적재",
    start_date=pendulum.datetime(2026, 12, 7, tz="Asia/Seoul"),
    # 기존 cron의 지점 실행 이력과 논리 시각이 겹치지 않도록 다음 지점으로 전진합니다.
    schedule=DeltaTriggerTimetable(timedelta(minutes=30)),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["news", "naver", "postgres", "taskflow"],
) as dag:

    @task(task_id="plan_collection_time")
    def plan_collection_time(
        minimum_minutes: str, maximum_minutes: str, run_id: str, started_at: str,
    ) -> str:
        """같은 DagRun은 재시도에도 동일한 대기 목표 시각을 사용합니다."""
        from datetime import datetime, timedelta
        import random

        minimum, maximum = int(minimum_minutes), int(maximum_minutes)
        if not 30 <= minimum <= maximum:
            raise ValueError("수집 대기 시간은 30 <= 최소 분 <= 최대 분이어야 합니다.")
        start = datetime.fromisoformat(started_at)
        if start.tzinfo is None:
            raise ValueError("수집 회차 시작 시각에 시간대가 필요합니다.")
        seconds = random.Random(run_id).randint(minimum * 60, maximum * 60)
        target = start + timedelta(seconds=seconds)
        print(f"[다음 수집] {seconds}초 대기, 목표 시각 {target.isoformat()}", flush=True)
        return target.isoformat()

    planned = plan_collection_time(
        minimum_minutes="{{ var.value.get('news_collector_min_interval_minutes', '30') }}",
        maximum_minutes="{{ var.value.get('news_collector_max_interval_minutes', '45') }}",
        run_id="{{ dag.dag_id }}:{{ run_id }}",
        started_at="{{ dag_run.start_date.isoformat() }}",
    )
    wait = DateTimeSensorAsync(
        task_id="wait_for_collection",
        target_time=str(planned),
    )

    @task.kubernetes(
        task_id="collect_and_store",
        name="naver-postgres-collector",
        namespace="airflow",
        image="{{ var.value.news_collector_postgres_image }}",
        service_account_name="airflow-task",
        in_cluster=True,
        base_container_name="base",
        env_vars=[
            k8s.V1EnvVar(
                name="OPENROUTER_API_KEY_SECRET",
                value="projects/final-project-513508/secrets/openrouter-api-key/versions/latest",
            ),
            k8s.V1EnvVar(
                name="PGPASSWORD_SECRET",
                value="projects/final-project-513508/secrets/news-db-password/versions/latest",
            ),
            k8s.V1EnvVar(name="PGHOST", value="cloud-sql-proxy"),
            k8s.V1EnvVar(name="PGPORT", value="5432"),
            k8s.V1EnvVar(name="PGDATABASE", value="newsdb"),
            k8s.V1EnvVar(name="PGUSER", value="news_app"),
        ],
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "250m", "memory": "256Mi"},
            limits={"cpu": "1", "memory": "1Gi"},
        ),
        get_logs=True,
        do_xcom_push=False,
        startup_timeout_seconds=600,
        execution_timeout=timedelta(hours=1),
        on_finish_action="delete_pod",
        log_pod_spec_on_failure=False,
    )
    def collect_news(
        text_model: str, temperature: str, run_id: str, max_articles: str,
        time_budget_seconds: str, max_attempts: str, discard_previous_unfinished: str,
        min_delay: str, max_delay: str, completed_retention_days: str,
        workers: str = "1", shutdown_grace_seconds: str = "180",
    ) -> None:
        import json
        import subprocess
        import sys

        def positive_integer(name: str, value: str) -> int:
            try:
                number = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}는 양의 정수여야 합니다.") from exc
            if number < 1:
                raise ValueError(f"{name}는 양의 정수여야 합니다.")
            return number

        worker_count = positive_integer("workers", workers)
        if worker_count > 8:
            raise ValueError("workers는 1~8 범위여야 합니다.")
        budget = positive_integer("time_budget_seconds", time_budget_seconds)
        grace = positive_integer("shutdown_grace_seconds", shutdown_grace_seconds)
        if grace > 900:
            raise ValueError("shutdown_grace_seconds는 1~900 범위여야 합니다.")
        # Secret Manager·DB 시작 준비는 collector의 run() 시간 예산보다 먼저 수행됩니다.
        startup_margin_seconds = 120
        hard_timeout_seconds = budget + grace + startup_margin_seconds
        # Pod 준비 최대 600초도 포함해 Airflow 실행 상한 3600초 안에 둡니다.
        if hard_timeout_seconds > 3000:
            raise ValueError("수집 예산 + 종료 유예 + 준비 여유 120초는 3000초 이하여야 합니다.")

        print(json.dumps({
            "event": "collector_wrapper_start", "severity": "INFO", "run_id": run_id,
            "workers": worker_count, "hard_timeout_seconds": hard_timeout_seconds,
        }, ensure_ascii=False), flush=True)
        try:
            subprocess.run(
                [
                    sys.executable, "-m", "generate.collect_naver",
                    "--text-model", text_model,
                    "--temperature", str(temperature),
                    "--run-id", run_id,
                    "--max-articles", str(max_articles),
                    "--time-budget-seconds", str(budget),
                    "--max-attempts", str(max_attempts),
                    "--discard-previous-unfinished", str(discard_previous_unfinished),
                    "--min-delay", str(min_delay),
                    "--max-delay", str(max_delay),
                    "--completed-retention-days", str(completed_retention_days),
                    "--workers", str(worker_count),
                    "--shutdown-grace-seconds", str(grace),
                ],
                check=True,
                cwd="/app",
                timeout=hard_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            # run(timeout=...)은 자식을 kill하고 회수한 후 예외를 발생시킵니다.
            # 명령/환경/응답을 출력하지 않고 Airflow에 실패를 전파합니다.
            print(json.dumps({
                "event": "collector_wrapper_timeout", "severity": "ERROR", "run_id": run_id,
                "hard_timeout_seconds": hard_timeout_seconds, "error_type": "TimeoutExpired",
            }, ensure_ascii=False), flush=True)
            raise


    collect = collect_news(
        text_model="{{ var.value.generator_text_model }}",
        temperature="{{ var.value.generator_temperature }}",
        run_id="{{ dag.dag_id }}:{{ run_id }}",
        max_articles="{{ var.value.get('news_collector_max_articles', '250') }}",
        time_budget_seconds="{{ var.value.get('news_collector_time_budget_seconds', '1200') }}",
        max_attempts="{{ var.value.get('news_collector_max_attempts', '5') }}",
        discard_previous_unfinished="{{ var.value.get('news_collector_discard_previous_unfinished', 'true') }}",
        min_delay="{{ var.value.get('news_collector_min_delay_seconds', '2') }}",
        max_delay="{{ var.value.get('news_collector_max_delay_seconds', '5') }}",
        completed_retention_days="{{ var.value.get('news_collector_completed_retention_days', '7') }}",
        workers="{{ var.value.get('news_collector_workers', '1') }}",
        shutdown_grace_seconds="{{ var.value.get('news_collector_shutdown_grace_seconds', '180') }}",
    )
    planned >> wait >> collect
