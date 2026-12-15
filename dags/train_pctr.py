"""[파이프라인 구간: 학습 → 서빙] 매일 PCTR 모델 두 개(A/B arm)를 학습하고, champion이 바뀌면 추론 서버를 롤링 재시작하는 DAG.

train_pctr(LightGBM, pctr)와 train_pctr_xgb(XGBoost, pctr_xgb) Pod가 차례로 돈다. Pod마다 training set을 만들고
바로 학습한다(파일을 같은 Pod 안에서만 주고받는다). 두 Pod는 같은 TRAIN_END로 같은 구간의 training set을 만든다.
그래서 training set 쿼리(BigQuery·Feast offline)가 하루 두 번 돈다. 12/9 실행 구간 기준 한 번에 약 0.21GB를 읽는다
(entity 쿼리 dry run 59.6MB + Feast 원천 표 4개 전체 146MB 상한). 두 번째는 하루 약 0.21GB, 한 달 약 6GB 더 읽는다.
GCS에 한 번만 쓰고 같이 읽는 방식은 쓰기 권한·정리 규칙이 새로 필요해 행 수가 늘면 바꾼다.
한 Pod에 둘을 넣지 않은 것은 재시도(retries) 때 이미 등록한 LightGBM을 다시 학습·등록하지 않게 하려는 것이다.
동시에 띄우지 않은 것은 worker 노드(e2-highmem-2, 16GB, Pod용 약 12.8Gi)에 requests 10Gi Pod 두 개가 같이 뜨지 않아서다.
train_pctr_xgb는 train_pctr가 끝나거나 skip돼도 돈다(trigger_rule=none_failed). train_pctr가 실패하면 돌지 않는다.
종료 코드 96(학습 이미지에 train_xgb.py 없음)·98(champion 유지)·99(클릭 부족)는 skipped가 된다.
96은 DAG를 학습 이미지보다 먼저 배포한 날(train_work_image에 training/train_xgb.py가 아직 없다)을 위한 임시 가드다.
train_pctr_xgb에만 있고, training set을 만들기 전에 확인하고 건너뛴다. 새 이미지로 바뀐 것을 확인하면 지운다. 그날 train_result는 skipped, DAG run은 success다.
종료 코드 97(데이터 품질 실패: 수집 중단이나 품질 기준 위반, training/data_quality.py)은 재시도 없이 failed가 된다.
같은 데이터로 다시 돌려도 같은 결과라 BigQuery·Feast 조회를 반복하지 않는다. 그 밖의 실패(1 등)는 retries만큼 다시 돈다.
restart_inference_server는 학습 결과와 상관없이(trigger_rule=all_done) 매번 돈다.
학습이 실패하면 train_result가 upstream_failed가 되어 DAG run은 실패로 남는다.
task가 최종 실패하면 slack_alert.notify_failure가 Variable slack_webhook_url로 Slack에 알린다(없으면 건너뜀).
Slack에는 고정 요약과 로그 주소만 간다. 실패 이유는 Airflow 로그(Pod 로그의 "데이터 품질 실패:" 줄)에서 본다.
A/B arm마다 읽는 모델(SERVING_ARMS, serving/ab.yaml과 같다)의 MLflow 버전과 추론 서버 Deployment의
annotation(news-rec/champion-version, 값은 "pctr 버전" 또는 "pctr 버전,pctr_xgb 버전")이 다를 때만 재시작한다.
그래서 alias를 옮긴 직후 Pod가 죽거나 재시작이 실패해도, 다음 실행(재시도·다음 날)이 다시 맞춘다.
추론 서버는 시작할 때만 models:/pctr@champion·pctr_xgb@champion을 읽으므로 재시작해야 새 모델이 나간다.
새 Pod가 준비되지 않으면 쿠버네티스가 이전 Pod를 남겨 두고, 이 DAG는 실패한다.

Airflow Variables:
  train_work_image, gcp_project_id, feast_registry_path, feast_bq_temp_dataset, mlflow_tracking_uri (필수)
  train_include_simulator(기본 false. 가상 독자 로그로도 학습할 때만 true),
  data_valid_from(선택. 이 시각 이후 로그만 학습·피처에 쓴다. build_feast_sources와 같은 값.
    바꿀 때는 02:00 KST build_feast_sources 실행 전에 바꿔야 원천 표가 먼저 새 값으로 다시 만들어진다), train_days(기본 14), clean_bq_dataset(기본 clean), valkey_host, inference_namespace(기본 inference),
  inference_deployment(기본 inference-server),
  slack_webhook_url(선택. 실패 알림을 보낼 Slack Incoming Webhook 주소. dags/slack_alert.py)
  inference_namespace·inference_deployment를 바꾸면 RBAC(airflow-restart-inference)의 대상도 같이 바꿔야 한다.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

from airflow.exceptions import AirflowException, AirflowFailException, AirflowSkipException
from airflow.models import Variable
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.python import PythonOperator
from airflow.sdk import DAG
from airflow.timetables.interval import CronDataIntervalTimetable
from kubernetes.client import models as k8s

import slack_alert   # 같은 dags/ 폴더. Airflow 3가 DAG 번들 폴더(dags_folder)를 sys.path에 넣는다

NAMESPACE = os.environ.get("FEAST_WORK_NAMESPACE", "airflow")
SERVICE_ACCOUNT = os.environ.get("FEAST_WORK_SERVICE_ACCOUNT", "airflow-task")
REQUIRED_VARS = ["train_work_image", "gcp_project_id", "feast_registry_path",
                 "feast_bq_temp_dataset", "mlflow_tracking_uri"]
ROLLOUT_TIMEOUT_S = 600
# 이름은 A/B 전과 같게 둔다(이미 붙은 annotation과 비교하려고). 값은 SERVING_ARMS 순서의 버전을 쉼표로 이은 것이다.
VERSION_ANNOTATION = "news-rec/champion-version"
# 추론 서버가 A/B arm마다 읽는 (등록 모델, alias). serving/ab.yaml arms 순서·값과 같아야 한다(tests/test_train_pctr_dag.py가 확인).
SERVING_ARMS = (("pctr", "champion"), ("pctr_xgb", "champion"))
# 학습 Pod 종료 코드. 98·99는 training/train_lgbm.py·train_xgb.py와 같다. 96은 아래 train_pod 명령이 낸다.
# 97(데이터 품질 실패)은 skip이 아니라 TrainPodOperator가 재시도 없이 failed로 끝낸다(NO_RETRY_EXIT_CODES).
SCRIPT_MISSING, NOT_PROMOTED, NOT_ENOUGH_CLICKS = 96, 98, 99

# training/data_quality.py EXIT_CODE. 다시 돌려도 같은 데이터라 재시도하지 않는다.
NO_RETRY_EXIT_CODES = {97}


def exit_code(remote_pod, container: str) -> int | None:
    """Pod의 학습 컨테이너 종료 코드. 끝나지 않았거나 Pod가 없으면 None."""
    statuses = (remote_pod.status.container_statuses if remote_pod and remote_pod.status else None) or []
    status = next((x for x in statuses if x.name == container), None)
    terminated = status.state.terminated if status and status.state else None
    return terminated.exit_code if terminated else None


class TrainPodOperator(KubernetesPodOperator):
    """KubernetesPodOperator와 같고, 종료 코드가 NO_RETRY_EXIT_CODES면 retries가 남아도 바로 failed로 끝낸다.

    KPO는 Pod 실패를 모두 AirflowException으로 내서 retries만큼 다시 돈다. AirflowFailException으로 바꾸면
    Airflow가 재시도를 건너뛰고 on_failure_callback(Slack 알림)을 바로 부른다.
    """

    def cleanup(self, pod, remote_pod, xcom_result=None, context=None):
        try:
            super().cleanup(pod, remote_pod, xcom_result=xcom_result, context=context)
        except AirflowSkipException:   # AirflowException의 하위 클래스라 먼저 그대로 보낸다
            raise
        except AirflowException as exc:
            code = exit_code(remote_pod, self.base_container_name)
            if code is None:
                # remote_pod가 없거나 학습 컨테이너에 terminated가 없다(노드 유실 등). 97인지 알 수 없으니
                # 일반 실패로 retries를 따른다. 다음 시도가 97을 읽으면 그때 재시도 없이 멈춘다.
                self.log.warning("학습 Pod 종료 코드를 읽지 못했다(remote_pod 또는 terminated 없음). "
                                 "일반 실패로 보고 retries만큼 다시 돈다.")
            if code in NO_RETRY_EXIT_CODES:
                raise AirflowFailException(
                    f"학습 Pod 종료 코드 {code}: 데이터 품질 실패. 재시도하지 않는다. "
                    "이유는 로그의 '데이터 품질 실패:' 줄에 있다.") from exc
            raise


def check_config(**context) -> None:
    """필수 Variable이 없으면 Pod를 띄우기 전에 실패한다."""
    missing = [key for key in REQUIRED_VARS if not Variable.get(key, default_var=None)]
    if missing:
        raise AirflowException(f"Airflow Variable이 없다: {', '.join(missing)}")


def rollout_done(deployment) -> bool:
    """kubectl rollout status와 같은 기준: 새 버전 Pod만 남고 모두 사용 가능하다."""
    want, status = deployment.spec.replicas or 1, deployment.status
    return ((status.observed_generation or 0) >= deployment.metadata.generation
            and (status.updated_replicas or 0) == want
            and (status.replicas or 0) == want
            and (status.available_replicas or 0) == want)


def alias_version(tracking_uri: str, alias: str = "champion", model_name: str = "pctr") -> str | None:
    """MLflow REST로 등록 모델 alias의 버전을 읽는다. 등록 모델이나 alias가 없으면 None.
    Airflow 이미지에 mlflow 패키지가 없어도 된다."""
    query = urllib.parse.urlencode({"name": model_name, "alias": alias})
    url = f"{tracking_uri.rstrip('/')}/api/2.0/mlflow/registered-models/alias?{query}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return str(json.load(response)["model_version"]["version"])
    except urllib.error.HTTPError as exc:
        # 등록 모델이 없으면 404 RESOURCE_DOES_NOT_EXIST, 모델은 있는데 alias만 없으면 400 INVALID_PARAMETER_VALUE.
        # training/train_lgbm.py의 log_mlflow와 같은 기준으로 둘 다 "alias 없음"으로 본다. 나머지는 장애다.
        try:
            code = json.loads(exc.read() or b"{}").get("error_code")
        except ValueError:
            code = None
        if code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def uses_model_uri(deployment) -> bool:
    """추론 서버가 MLflow champion(MODEL_URI)을 읽게 설정돼 있는가. 아니면 재시작해도 모델이 안 바뀐다."""
    return any(env.name == "MODEL_URI" and env.value
               for container in deployment.spec.template.spec.containers for env in (container.env or []))


def serving_versions(tracking_uri: str) -> str | None:
    """추론 서버가 읽어야 할 버전들. "8"(treatment 모델 없음) 또는 "8,3"(pctr,pctr_xgb). 첫 arm 모델이 없으면 None.

    추론 서버는 A/B arm마다 SERVING_ARMS 모델을 시작할 때 읽는다(serving/ab.yaml).
    하나라도 바뀌면 재시작해야 한다. 첫 arm 뒤의 모델이 없으면 그 뒤는 비운다(예전 annotation "6"과 같은 값).
    """
    versions = [alias_version(tracking_uri, alias, model) for model, alias in SERVING_ARMS]
    if versions[0] is None:
        return None
    return ",".join(v if v is not None else "" for v in versions).rstrip(",")


def describe(versions: str | None) -> str:
    """annotation 값 "8,3" → "pctr v8, pctr_xgb v3". 로그용."""
    if not versions:
        return "버전 표시 없음"
    parts = versions.split(",")
    return ", ".join(f"{model} " + (f"v{parts[i]}" if i < len(parts) and parts[i] else "없음")
                     for i, (model, _) in enumerate(SERVING_ARMS))


def restart_inference_server(**context) -> None:
    """A/B arm 모델 버전과 추론 서버 annotation이 다를 때만 재시작하고, 새 Pod가 준비될 때까지 기다린다."""
    from kubernetes import client, config

    version = serving_versions(Variable.get("mlflow_tracking_uri"))
    if version is None:
        raise AirflowSkipException(f"MLflow에 {SERVING_ARMS[0][0]}@{SERVING_ARMS[0][1]}이 아직 없다")
    config.load_incluster_config()
    apps = client.AppsV1Api()
    namespace = Variable.get("inference_namespace", default_var="inference")
    name = Variable.get("inference_deployment", default_var="inference-server")
    deployment = apps.read_namespaced_deployment(name, namespace)
    if not uses_model_uri(deployment):
        raise AirflowSkipException(f"{namespace}/{name}에 MODEL_URI가 없다. 재시작해도 {describe(version)}을 읽지 않는다")
    serving = (deployment.spec.template.metadata.annotations or {}).get(VERSION_ANNOTATION)
    if serving == version and rollout_done(deployment):
        raise AirflowSkipException(f"{namespace}/{name}이 이미 {describe(version)}을 서빙한다")
    if serving != version:
        # 재시작 annotation과 버전 annotation을 한 번에 바꾼다. 롤아웃이 실패해도 다음 실행이 다시 기다린다.
        now = datetime.now(timezone.utc).isoformat()
        apps.patch_namespaced_deployment(name, namespace, {"spec": {"template": {"metadata": {"annotations": {
            "kubectl.kubernetes.io/restartedAt": now, VERSION_ANNOTATION: version}}}}})
        print(f"{namespace}/{name} 재시작: {describe(serving)} → {describe(version)}")
    deadline = time.monotonic() + ROLLOUT_TIMEOUT_S
    while time.monotonic() < deadline:
        if rollout_done(apps.read_namespaced_deployment(name, namespace)):
            print(f"{namespace}/{name} 재시작 끝 ({describe(version)})")
            return
        time.sleep(10)
    raise AirflowException(f"{namespace}/{name}의 새 Pod가 {ROLLOUT_TIMEOUT_S}초 안에 준비되지 않았다")


def train_pod(task_id: str, script: str, model_out: str, skip_if_missing: bool = False,
              **kwargs) -> "TrainPodOperator":
    """training set을 만들고 script로 학습하는 Pod. LightGBM·XGBoost가 같은 설정을 쓴다.

    skip_if_missing=True면 이미지에 script가 없을 때 96(skipped)으로 끝낸다. train_xgb.py만 쓴다.
    train_lgbm.py는 옛 이미지에도 있으므로, 없으면 조용히 넘기지 않고 실패하는 것이 맞다.
    """
    guard = ""
    if skip_if_missing:
        # 임시: 학습 이미지가 아직 옛 버전이라 script가 없으면 training set을 만들지 않고 96(skipped)으로 끝낸다.
        # 날짜 제한이 없어 이미지에서 빠지면 매일 조용히 skip되므로, 새 이미지 배포를 확인하면 지운다.
        guard = (f"if [ ! -f /app/training/{script} ]; then "
                 f"echo 'train_work_image에 training/{script}가 없다. 학습 이미지를 바꾸기 전이라 건너뛴다' >&2; "
                 f"exit {SCRIPT_MISSING}; fi; ")
    return TrainPodOperator(
        task_id=task_id,
        name=task_id.replace("_", "-"),
        image="{{ var.value.train_work_image }}",
        cmds=["sh", "-c"],
        arguments=[guard +
                   "python /app/training/build_training_set.py && "
                   f"python /app/training/{script} --training-set /tmp/training_set.parquet "
                   f"--model-out {model_out}"],
        skip_on_exit_code=[SCRIPT_MISSING, NOT_PROMOTED, NOT_ENOUGH_CLICKS],   # 97은 TrainPodOperator가 재시도 없이 실패시킨다
        log_pod_spec_on_failure=False,   # 실패 예외에 V1Pod 전체(env·설정)를 넣지 않는다. 이유는 Pod 로그에 있다
        # worker 풀에서만 띄운다(infra #96부터 Spot이 아닌 일반 VM). 고정 노드에는 Airflow·Valkey·MLflow가 있다.
        node_selector={"pool": "worker"},
        tolerations=[k8s.V1Toleration(key="workload", operator="Equal", value="worker", effect="NoSchedule")],
        retries=2,   # 노드 생성 지연·이미지 pull 실패 같은 일시 오류에 다시 돈다
        # worker 풀은 평소 0대라 노드 생성·이미지 pull에 시간이 걸린다(generate_news와 같은 값)
        startup_timeout_seconds=600,
        execution_timeout=timedelta(hours=1),
        namespace=NAMESPACE,
        service_account_name=SERVICE_ACCOUNT,
        image_pull_policy="IfNotPresent",
        # 가짜 로그 103,244행 학습의 최대 메모리가 2.2GB였다(로컬, 쓰는 행만 행렬로 만든 뒤).
        # 12/9 운영 실행과 같은 training set(73,092행)으로 LightGBM 2.5GB, XGBoost 2.3GB였다(로컬 max RSS).
        # 12/12 운영 training set 149,234행(14일)에서 limits 5Gi로 OOMKilled됐다(#112). 그래서 10Gi로 올린다.
        # requests를 limits와 같게 둔다. requests가 더 작으면 매시 작업 Pod(각 2Gi)와 같은 노드에 올라가고,
        # 노드 메모리가 모자랄 때 requests보다 많이 쓰는 학습 Pod가 먼저 Evicted된다(infra PR #128 리뷰).
        # worker 노드 e2-highmem-2(16GB)는 Pod가 쓸 수 있는 메모리가 약 12.8Gi라 10Gi가 들어간다(infra #127).
        container_resources=k8s.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "10Gi"},
            limits={"cpu": "2", "memory": "10Gi"},
        ),
        env_vars={
            "GCP_PROJECT_ID": "{{ var.value.gcp_project_id }}",
            "TRAIN_END": "{{ data_interval_end.isoformat() }}",
            "TRAIN_DAYS": "{{ var.value.get('train_days', '14') }}",
            "TRAINING_SET": "/tmp/training_set.parquet",
            "OMP_NUM_THREADS": "2",   # CPU limit 2와 맞춘다. 없으면 LightGBM·XGBoost가 노드 전체 코어 수만큼 스레드를 띄운다
            "TRAIN_INCLUDE_SIMULATOR": "{{ var.value.get('train_include_simulator', 'false') }}",
            "DATA_VALID_FROM": "{{ var.value.get('data_valid_from', '') }}",
            "CLEAN_BQ_DATASET": "{{ var.value.get('clean_bq_dataset', 'clean') }}",
            "FEAST_FS_YAML": "feature_store.gcp.yaml",
            "FEAST_REGISTRY_PATH": "{{ var.value.feast_registry_path }}",
            "FEAST_BQ_TEMP_DATASET": "{{ var.value.feast_bq_temp_dataset }}",
            "VALKEY_HOST": "{{ var.value.get('valkey_host', 'valkey.valkey.svc.cluster.local') }}",
            "MLFLOW_TRACKING_URI": "{{ var.value.mlflow_tracking_uri }}",
        },
        get_logs=True,
        on_finish_action="delete_pod",
        **kwargs,
    )


with DAG(
    dag_id="train_pctr",
    start_date=datetime(2026, 11, 1),
    # 매일 02:30 KST. 정각의 적재 DAG들과 겹치지 않게 30분에 둔다.
    schedule=CronDataIntervalTimetable("30 17 * * *", timezone="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10),
                  "on_failure_callback": slack_alert.notify_failure},
    tags=["train", "pctr"],
) as dag:
    check = PythonOperator(task_id="check_config", python_callable=check_config)

    # control arm(LightGBM, MLflow pctr)
    train = train_pod("train_pctr", "train_lgbm.py", "/tmp/lgbm.txt")
    # treatment arm(XGBoost, MLflow pctr_xgb). LightGBM이 champion을 유지(98)·클릭 부족(99)으로 skip돼도 돈다.
    train_xgb = train_pod("train_pctr_xgb", "train_xgb.py", "/tmp/xgb.json", skip_if_missing=True,
                          trigger_rule="none_failed")

    # 학습이 실패·skip돼도 돈다. champion과 서빙 버전이 같으면 skip한다.
    restart = PythonOperator(task_id="restart_inference_server", python_callable=restart_inference_server,
                             trigger_rule="all_done")

    # restart가 all_done이라 그것만 leaf면 학습이 실패해도 run이 success가 된다.
    # 학습 결과를 DAG run 상태에 남기는 leaf를 하나 더 둔다(train 실패 → upstream_failed → run 실패, skip → skip).
    train_result = EmptyOperator(task_id="train_result")

    check >> train >> train_xgb >> restart
    [train, train_xgb] >> train_result
