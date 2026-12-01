"""[집계] 5분마다 작업 Pod에서 Cloud SQL 원본을 읽고 순위 버전을 저장합니다."""

import os
from datetime import timedelta
from pathlib import Path

import pendulum
import yaml
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.sdk import DAG
from airflow.timetables.interval import CronDataIntervalTimetable


# 기본 namespace·실행 계정은 YAML에서 읽고, 환경변수가 있으면 덮어씁니다.
NAMESPACE = os.environ.get("RANKING_WORK_NAMESPACE")
SERVICE_ACCOUNT = os.environ.get("RANKING_WORK_SERVICE_ACCOUNT")
POD_TEMPLATE_FILE = Path(__file__).resolve().parent / "pod_templates" / "news-rankings.yaml"
# pod_template_file은 파일 경로만 렌더링하므로, 내부 Variable도 렌더링되도록 dict로 전달합니다.
POD_TEMPLATE = yaml.safe_load(POD_TEMPLATE_FILE.read_text(encoding="utf-8"))


# 수동 실행도 run_after를 5분 경계로 내려 고정합니다. 재시도는 같은 값을 사용합니다.
SNAPSHOT_TEMPLATE = (
    "{% set end = data_interval_end | default(dag_run.run_after, true) %}"
    "{{ end.replace(minute=(end.minute // 5) * 5, second=0, microsecond=0).isoformat() }}"
)

with DAG(
    dag_id="build_news_rankings",
    description="Cloud SQL 조회·좋아요 원본을 집계하여 불변 순위 버전 저장",
    start_date=pendulum.datetime(2026, 11, 30, tz="UTC"),
    schedule=CronDataIntervalTimetable("*/5 * * * *", timezone="UTC"),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(seconds=30)},
    tags=["news", "ranking"],
) as dag:
    aggregate_and_store = KubernetesPodOperator(
        task_id="aggregate_and_store",
        name="news-rankings",
        namespace=NAMESPACE,
        service_account_name=SERVICE_ACCOUNT,
        image="{{ var.value.ranking_work_image }}",
        image_pull_policy="IfNotPresent",
        cmds=["python", "-m", "ranking.build_news_rankings"],
        arguments=["--snapshot-at", SNAPSHOT_TEMPLATE],
        pod_template_dict=POD_TEMPLATE,
        base_container_name="base",
        in_cluster=True,
        get_logs=True,
        do_xcom_push=False,
        startup_timeout_seconds=120,
        execution_timeout=timedelta(minutes=3),
        on_finish_action="delete_pod",
        log_pod_spec_on_failure=False,
    )
