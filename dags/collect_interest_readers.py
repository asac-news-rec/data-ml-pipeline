"""수집: 기존 관심사 독자 쿠키를 유지하는 Node+k6 Pod를 수동 실행합니다.

frontend #75 이미지와 전용 PVC/Secret이 먼저 필요합니다. 스키마 변경은 없지만
합성 행동은 피처·학습에 포함됩니다(docs/interest-collector.md). 서버 1시간 검증 후
duration_seconds=86400으로 확대합니다.
"""
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import DAG, Param
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator


with DAG(
    dag_id="collect_interest_readers",
    description="관심사 가상 독자 지속 수집 (수동 1시간/24시간)",
    start_date=pendulum.datetime(2026, 12, 2, tz="Asia/Seoul"),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 0},
    params={"duration_seconds": Param(3600, type="integer", enum=[3600, 86400])},
    tags=["ingest", "synthetic", "interest"],
) as dag:
    collect = KubernetesPodOperator(
        task_id="collect",
        name="interest-reader-collector",
        namespace="airflow",
        image="{{ var.value.interest_collector_image }}",
        pod_template_file=str(Path(__file__).parent / "pod_templates" / "interest-collector.yaml"),
        base_container_name="base",
        # Preserve the image ENTRYPOINT: tini + flock are part of correctness.
        env_vars={
            "BASE_URL": "{{ var.value.interest_collector_base_url }}",
            "ALLOW_REMOTE_LOAD": "1",
            "DURATION_SECONDS": "{{ params.duration_seconds }}",
            "VUS": "100",
            "LIKE_EVERY": "3",
            "PATTERNS": "/collection/inputs/patterns.json",
            "MAPPING": "/collection/inputs/mapping.json",
            "COLLECT_STATE_DIR": "/collection/state",
            "COLLECT_OUTPUT_DIR": "/collection/reports",
            "COLLECT_KEY_FILE": "/var/run/collector-key/state.key",
            "COLLECT_MIN_INTERVAL_SECONDS": "1500",
            "COLLECT_MAX_INTERVAL_SECONDS": "2100",
            "COLLECT_INITIAL_SPREAD_SECONDS": "1500",
            "COLLECT_RESUME_SPREAD_SECONDS": "60",
            "COLLECT_NIGHT_MULTIPLIER": "3",
            "COLLECT_VERIFY_AFTER": "1",
        },
        in_cluster=True,
        get_logs=True,
        do_xcom_push=False,
        reattach_on_restart=True,
        startup_timeout_seconds=600,
        schedule_timeout_seconds=600,
        execution_timeout=timedelta(hours=26),
        active_deadline_seconds=93000,
        termination_grace_period=60,
        on_finish_action="delete_pod",
        log_pod_spec_on_failure=False,
        log_events_on_failure=False,
    )
