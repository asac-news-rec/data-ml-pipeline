"""가상 뉴스 생성 → 기사 검증 → Cloud SQL 적재 배치를 GKE Pod로 실행합니다."""

from datetime import timedelta
from pathlib import Path

import pendulum
from airflow.sdk import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator


# 실제 업로드한 전체 이미지 주소를 Airflow Variable generator_work_image에 등록합니다.
POD_TEMPLATE_FILE = str(Path(__file__).resolve().parent / "pod_templates" / "news-generator.yaml")
TEXT_MODEL = "{{ var.value.generator_text_model }}"
IMAGE_MODEL = "{{ var.value.generator_image_model }}"
TEMPERATURE = "{{ var.value.generator_temperature }}"
IMAGE_BASE_URL = "https://storage.googleapis.com/final-project-513508-news-thumbnails/images"
# Pod 템플릿에서도 같은 경로에 결과 저장소를 마운트해야 합니다.
OUTPUT_ROOT = "/mnt/news-output"

with DAG(
    dag_id="generate_news",
    description="OpenRouter 기사·썸네일 생성 및 Cloud SQL 적재",
    start_date=pendulum.datetime(2026, 11, 18, tz="Asia/Seoul"),
    schedule="*/5 * * * *",
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=True,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["news", "generation"],
) as dag:
    KubernetesPodOperator(
        task_id="generate_and_store",
        name="news-generator",
        namespace="airflow",
        image="{{ var.value.generator_work_image }}",
        # 인프라가 준비한 템플릿에서 실행 계정·볼륨·Secret·DB 연결을 받습니다.
        pod_template_file=POD_TEMPLATE_FILE,
        base_container_name="base",
        cmds=["python", "-m", "generate.generate"],
        arguments=[
            "--text-model", TEXT_MODEL,
            "--image-model", IMAGE_MODEL,
            "--temperature", TEMPERATURE,
            "--count", "1",
            "--output-root", OUTPUT_ROOT,
            "--date", "{{ (data_interval_end | default(dag_run.run_after, true)).in_timezone('Asia/Seoul').strftime('%Y-%m-%d') }}",
            "--run-id", "{{ dag.dag_id }}:{{ run_id }}",
            "--image-base-url", IMAGE_BASE_URL,
            "--write-db",
        ],
        in_cluster=True,
        get_logs=True,
        do_xcom_push=False,
        startup_timeout_seconds=600,
        execution_timeout=timedelta(hours=1),
        on_finish_action="delete_pod",
        log_pod_spec_on_failure=False,
    )
