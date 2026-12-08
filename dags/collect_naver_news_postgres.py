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
    ) -> None:
        import subprocess
        import sys

        subprocess.run(
            [
                sys.executable, "-m", "generate.collect_naver",
                "--text-model", text_model,
                "--temperature", str(temperature),
                "--run-id", run_id,
                "--max-articles", str(max_articles),
                "--time-budget-seconds", str(time_budget_seconds),
                "--max-attempts", str(max_attempts),
                "--discard-previous-unfinished", str(discard_previous_unfinished),
                "--min-delay", str(min_delay),
                "--max-delay", str(max_delay),
                "--completed-retention-days", str(completed_retention_days),
            ],
            check=True,
            cwd="/app",
        )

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
    )
    planned >> wait >> collect
