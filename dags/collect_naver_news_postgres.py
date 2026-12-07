"""PVC 없이 PostgreSQL에 기사·대기열·재시도·요청 중단 상태를 저장합니다."""

from datetime import timedelta

from airflow.sdk import DAG, task
from kubernetes.client import models as k8s
import pendulum


with DAG(
    dag_id="collect_naver_news_postgres",
    description="네이버 원문 수집·AI 보강·PostgreSQL 적재 및 작업 상태 관리",
    start_date=pendulum.datetime(2026, 12, 7, tz="Asia/Seoul"),
    schedule="3,17,34,52 * * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["news", "naver", "postgres", "taskflow"],
) as dag:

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
        text_model: str, temperature: str, run_id: str, max_articles: int,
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
                "--min-delay", "2",
                "--max-delay", "5",
            ],
            check=True,
            cwd="/app",
        )

    collect_news(
        text_model="{{ var.value.generator_text_model }}",
        temperature="{{ var.value.generator_temperature }}",
        run_id="{{ dag.dag_id }}:{{ run_id }}",
        max_articles=50,
    )
