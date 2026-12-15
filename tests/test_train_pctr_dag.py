"""train_pctr: LightGBM·XGBoost 학습 Pod, A/B arm 모델 버전과 추론 서버 annotation을 비교해 필요할 때만 재시작한다."""
import importlib.util
import io
import json
import re
import sys
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

try:
    from airflow.exceptions import AirflowException, AirflowFailException, AirflowSkipException
except ImportError as exc:
    raise unittest.SkipTest(f"airflow가 없다: {exc}")

DAGS = Path(__file__).resolve().parents[1] / "dags"
sys.path.insert(0, str(DAGS))   # Airflow처럼 DAG 폴더를 sys.path에 둔다(slack_alert import)
spec = importlib.util.spec_from_file_location("train_pctr", DAGS / "train_pctr.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)


def deployment(annotation=None, model_uri="models:/pctr@champion", done=True):
    env = [SimpleNamespace(name="MODEL_URI", value=model_uri)] if model_uri else []
    annotations = {T.VERSION_ANNOTATION: annotation} if annotation else {}
    n = 1 if done else 0
    return SimpleNamespace(
        metadata=SimpleNamespace(generation=2),
        spec=SimpleNamespace(replicas=1, template=SimpleNamespace(
            metadata=SimpleNamespace(annotations=annotations),
            spec=SimpleNamespace(containers=[SimpleNamespace(env=env)]))),
        status=SimpleNamespace(observed_generation=2, updated_replicas=1, replicas=1, available_replicas=n))


class Restart(unittest.TestCase):
    def run_restart(self, champion, reads):
        apps = self.apps = MagicMock()
        apps.read_namespaced_deployment.side_effect = reads
        variables = {"mlflow_tracking_uri": "http://mlflow"}
        with patch.object(T, "serving_versions", return_value=champion), \
             patch.object(T.Variable, "get", side_effect=lambda k, default_var=None: variables.get(k, default_var)), \
             patch("kubernetes.config.load_incluster_config"), \
             patch("kubernetes.client.AppsV1Api", return_value=apps), \
             patch.object(T.time, "sleep"):
            T.restart_inference_server()
        return apps

    def test_no_champion_skips(self):
        with self.assertRaises(AirflowSkipException):
            self.run_restart(None, [deployment()])

    def test_without_model_uri_skips_without_patch(self):
        with self.assertRaises(AirflowSkipException):
            self.run_restart("5", [deployment(model_uri=None)])
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_same_version_and_ready_skips(self):
        with self.assertRaises(AirflowSkipException):
            self.run_restart("5", [deployment(annotation="5")])
        self.apps.patch_namespaced_deployment.assert_not_called()

    def test_new_champion_patches_both_annotations_and_waits(self):
        apps = self.run_restart("6", [deployment(annotation="5"), deployment(annotation="6", done=False),
                                      deployment(annotation="6")])
        body = apps.patch_namespaced_deployment.call_args.args[2]
        annotations = body["spec"]["template"]["metadata"]["annotations"]
        self.assertEqual(annotations[T.VERSION_ANNOTATION], "6")
        self.assertIn("kubectl.kubernetes.io/restartedAt", annotations)

    def test_missed_restart_is_recovered_next_run(self):
        """alias를 옮긴 직후 Pod가 죽어 재시작이 빠졌다: 다음 실행에서 서빙 v5 ≠ champion v6이라 재시작한다."""
        apps = self.run_restart("6", [deployment(annotation="5"), deployment(annotation="6")])
        apps.patch_namespaced_deployment.assert_called_once()

    def test_unfinished_rollout_waits_without_new_patch(self):
        """앞 실행의 롤아웃이 안 끝났다: 다시 patch하지 않고 기다린다. 시간 안에 안 끝나면 실패한다."""
        stuck = deployment(annotation="6", done=False)
        with patch.object(T, "ROLLOUT_TIMEOUT_S", 0), self.assertRaises(AirflowException):
            self.run_restart("6", [stuck, stuck])
        self.apps.patch_namespaced_deployment.assert_not_called()


class Dag(unittest.TestCase):
    def test_restart_runs_after_any_train_result(self):
        restart = T.dag.get_task("restart_inference_server")
        self.assertEqual(restart.trigger_rule, "all_done")
        self.assertEqual(restart.upstream_task_ids, {"train_pctr_xgb"})   # 두 학습이 모두 끝난 뒤 한 번

    def test_train_pods_wait_for_worker_node(self):
        for task_id in ("train_pctr", "train_pctr_xgb"):
            train = T.dag.get_task(task_id)
            self.assertEqual(train.startup_timeout_seconds, 600)
            self.assertEqual(train.execution_timeout.total_seconds(), 3600)
            self.assertEqual(train.container_resources.requests["memory"], "10Gi")
            self.assertEqual(train.container_resources.limits["memory"], "10Gi")
            self.assertEqual(train.skip_on_exit_code, [96, 98, 99])

    def run_pod_command(self, task_id, scripts):
        """Pod 명령의 /app/training/을 임시 폴더로 바꿔 호스트에서 돌린다. scripts는 그 폴더에 둘 가짜 스크립트 이름이다.

        가짜 스크립트는 받은 인자를 calls.txt에 한 줄로 남긴다. 실제 build_training_set.py(BigQuery)는 부르지 않는다."""
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            training = Path(tmp) / "training"
            training.mkdir()
            log = Path(tmp) / "calls.txt"
            for name in scripts:
                (training / name).write_text(
                    "import sys\n"
                    f"open({str(log)!r}, 'a').write(' '.join([{name!r}] + sys.argv[1:]) + '\\n')\n", "utf-8")
            command = (T.dag.get_task(task_id).arguments[0]
                       .replace("python /app/training/", f"{sys.executable} {training}/")
                       .replace("/app/training/", f"{training}/"))
            self.assertNotIn("/app/", command)
            result = subprocess.run(["sh", "-c", command], capture_output=True, text=True, timeout=30)
            calls = log.read_text("utf-8").splitlines() if log.exists() else []
        return result, calls

    def test_missing_xgb_script_in_old_image_skips_before_building_training_set(self):
        """DAG가 학습 이미지보다 먼저 배포된 날: train_xgb.py가 없으면 BigQuery를 읽기 전에 96(skipped)으로 끝난다."""
        result, calls = self.run_pod_command("train_pctr_xgb", ["build_training_set.py", "train_lgbm.py"])
        self.assertEqual(result.returncode, T.SCRIPT_MISSING, result.stderr)
        self.assertEqual(T.SCRIPT_MISSING, 96)   # 97은 #91 데이터 품질 실패(재시도 없이 failed)가 쓴다
        self.assertIn("training/train_xgb.py가 없다", result.stderr)
        self.assertEqual(calls, [])   # build_training_set.py를 부르지 않았다

    def test_present_xgb_script_builds_then_trains(self):
        result, calls = self.run_pod_command("train_pctr_xgb", ["build_training_set.py", "train_xgb.py"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls, ["build_training_set.py",
                                 "train_xgb.py --training-set /tmp/training_set.parquet --model-out /tmp/xgb.json"])

    def test_lgbm_has_no_missing_script_guard(self):
        """train_lgbm.py는 옛 이미지에도 있다. 없으면 96으로 조용히 넘기지 않고 실패한다."""
        self.assertNotIn("if [ ! -f", T.dag.get_task("train_pctr").arguments[0])
        result, calls = self.run_pod_command("train_pctr", ["build_training_set.py"])
        self.assertNotIn(result.returncode, (0, T.SCRIPT_MISSING, T.NOT_PROMOTED, T.NOT_ENOUGH_CLICKS))
        self.assertEqual(calls, ["build_training_set.py"])

    def test_skipped_xgb_does_not_fail_the_run(self):
        """96으로 skip되면 train_result는 skipped(all_success), restart는 그대로 돈다(all_done). run은 success다."""
        self.assertEqual(T.dag.get_task("train_result").trigger_rule, "all_success")
        self.assertEqual(T.dag.get_task("restart_inference_server").trigger_rule, "all_done")

    def test_xgb_pod_runs_after_lgbm_with_same_training_window(self):
        """XGBoost는 LightGBM 다음에 같은 TRAIN_END·설정으로 돈다. LightGBM이 skip(98·99)돼도 돌고, 실패하면 돌지 않는다."""
        lgbm, xgb = T.dag.get_task("train_pctr"), T.dag.get_task("train_pctr_xgb")
        self.assertEqual(xgb.upstream_task_ids, {"train_pctr"})
        self.assertEqual(xgb.trigger_rule, "none_failed")
        self.assertEqual(lgbm.env_vars, xgb.env_vars)
        self.assertIn("training/train_lgbm.py", lgbm.arguments[0])
        self.assertIn("training/train_xgb.py", xgb.arguments[0])
        self.assertEqual((lgbm.name, xgb.name), ("train-pctr", "train-pctr-xgb"))

    def test_failed_training_fails_the_run(self):
        """restart(all_done)만 leaf면 학습이 실패해도 run이 success다. train_result leaf가 실패를 남긴다."""
        result = T.dag.get_task("train_result")
        self.assertEqual(result.upstream_task_ids, {"train_pctr", "train_pctr_xgb"})
        self.assertEqual(result.trigger_rule, "all_success")   # train 실패 → upstream_failed, skip → skip
        self.assertEqual({t.task_id for t in T.dag.leaves}, {"restart_inference_server", "train_result"})

    def test_serving_arms_match_ab_yaml(self):
        """재시작 조건(SERVING_ARMS)이 추론 서버가 읽는 arm 모델(serving/ab.yaml)과 같아야 한다."""
        import yaml
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "serving" / "ab.yaml").read_text("utf-8"))
        self.assertEqual(T.SERVING_ARMS, tuple((arm["model"], arm["alias"]) for arm in config["arms"]))

    def test_every_task_alerts_slack_on_failure(self):
        for task in T.dag.tasks:
            callbacks = task.on_failure_callback
            callbacks = callbacks if isinstance(callbacks, list) else [callbacks]
            self.assertIn(T.slack_alert.notify_failure, callbacks, task.task_id)


def finished_pod(code):
    """학습 컨테이너가 code로 끝난 Pod(KPO의 base 컨테이너)."""
    state = SimpleNamespace(terminated=SimpleNamespace(exit_code=code))
    return SimpleNamespace(metadata=SimpleNamespace(name="train-pctr-abc", namespace="airflow"),
                           status=SimpleNamespace(phase="Succeeded" if code == 0 else "Failed",
                                                  container_statuses=[SimpleNamespace(name="base", state=state)]))


class TrainPodExitCodes(unittest.TestCase):
    """학습 Pod 종료 코드 → train_pctr task 결과. provider의 KPO.cleanup을 실제로 거친다(쿠버네티스 호출만 막음)."""

    def finish(self, code):
        train = T.dag.get_task("train_pctr")
        pod = finished_pod(code)
        with patch.object(T.KubernetesPodOperator, "process_pod_deletion"), \
             patch.object(T.KubernetesPodOperator, "patch_already_checked"), \
             patch.object(T.KubernetesPodOperator, "is_istio_enabled", return_value=False):
            train.cleanup(pod=pod, remote_pod=pod, context={"ti": MagicMock()})

    def test_success_passes(self):
        self.finish(0)

    def test_not_promoted_and_low_clicks_skip(self):
        for code in (98, 99):
            with self.assertRaises(AirflowSkipException):
                self.finish(code)

    def test_data_quality_failure_fails_without_retry(self):
        """97(수집 중단·품질 기준 위반)은 AirflowFailException: retries가 남아도 재시도 없이 failed, Slack 알림."""
        with self.assertRaises(AirflowFailException) as ctx:
            self.finish(97)
        self.assertNotIn("remote_pod", str(ctx.exception))

    def test_other_failures_still_retry(self):
        """1(BigQuery 오류 등)은 일반 AirflowException이라 retries만큼 다시 돈다."""
        with self.assertRaises(AirflowException) as ctx:
            self.finish(1)
        self.assertNotIsInstance(ctx.exception, (AirflowFailException, AirflowSkipException))

    def test_unknown_exit_code_retries_with_warning(self):
        """terminated가 없어 종료 코드를 못 읽으면(노드 유실 등) 97인지 모르므로 일반 실패로 retries를 따른다."""
        train = T.dag.get_task("train_pctr")
        pod = finished_pod(1)
        pod.status.container_statuses[0].state = SimpleNamespace(terminated=None)
        with patch.object(T.KubernetesPodOperator, "process_pod_deletion"), \
             patch.object(T.KubernetesPodOperator, "patch_already_checked"), \
             patch.object(T.KubernetesPodOperator, "is_istio_enabled", return_value=False), \
             patch.object(type(train), "log", new_callable=MagicMock) as log, \
             self.assertRaises(AirflowException) as ctx:
            train.cleanup(pod=pod, remote_pod=pod, context={"ti": MagicMock()})
        self.assertNotIsInstance(ctx.exception, (AirflowFailException, AirflowSkipException))
        self.assertIn("종료 코드를 읽지 못했다", log.warning.call_args[0][0])
        self.assertIsNone(T.exit_code(None, "base"))

    def test_failure_message_has_no_pod_spec(self):
        """log_pod_spec_on_failure=False: 실패 예외에 V1Pod 전체(env 등)를 넣지 않는다."""
        self.assertFalse(T.dag.get_task("train_pctr").log_pod_spec_on_failure)
        with self.assertRaises(AirflowException) as ctx:
            self.finish(1)
        self.assertNotIn("remote_pod", str(ctx.exception))

    def test_exit_codes_match_training_scripts(self):
        # Airflow 환경에는 pandas가 없어 data_quality를 import하지 않고 소스에서 EXIT_CODE를 읽는다
        source = (DAGS.parent / "training" / "data_quality.py").read_text(encoding="utf-8")
        code = int(re.search(r"^EXIT_CODE = (\d+)", source, re.M).group(1))
        self.assertEqual(T.NO_RETRY_EXIT_CODES, {code})
        for task_id in ("train_pctr", "train_pctr_xgb"):
            task = T.dag.get_task(task_id)
            self.assertIsInstance(task, T.TrainPodOperator, task_id)
            self.assertEqual(set(task.skip_on_exit_code), {96, 98, 99}, task_id)
            self.assertFalse(set(task.skip_on_exit_code) & T.NO_RETRY_EXIT_CODES, task_id)


def http_error(code, error_code=None):
    body = json.dumps({"error_code": error_code}).encode() if error_code else b"<html>"
    return urllib.error.HTTPError("http://mlflow/x", code, "err", {}, io.BytesIO(body))


class AliasVersion(unittest.TestCase):
    def call(self, outcome):
        with patch.object(T.urllib.request, "urlopen") as urlopen:
            if isinstance(outcome, Exception):
                urlopen.side_effect = outcome
            else:
                urlopen.return_value.__enter__.return_value = io.BytesIO(json.dumps(outcome).encode())
            return T.alias_version("http://mlflow/")

    def test_200_returns_version(self):
        self.assertEqual(self.call({"model_version": {"version": "7"}}), "7")

    def test_404_no_model_is_none(self):
        self.assertIsNone(self.call(http_error(404, "RESOURCE_DOES_NOT_EXIST")))

    def test_400_no_alias_is_none(self):
        """모델은 등록됐는데 alias만 없다(첫 학습이 min_auc에 못 미침): champion 없음으로 skip한다."""
        self.assertIsNone(self.call(http_error(400, "INVALID_PARAMETER_VALUE")))

    def test_other_400_and_500_raise(self):
        for err in (http_error(400, "BAD_REQUEST"), http_error(500, "INTERNAL_ERROR"), http_error(502)):
            with self.assertRaises(urllib.error.HTTPError):
                self.call(err)


class ServingVersions(unittest.TestCase):
    def call(self, lgbm, xgb):
        versions = {"pctr": lgbm, "pctr_xgb": xgb}
        with patch.object(T, "alias_version", side_effect=lambda uri, alias, model: versions[model]) as read:
            result = T.serving_versions("http://mlflow")
        self.assertEqual([c.args for c in read.call_args_list],
                         [("http://mlflow", "champion", "pctr"), ("http://mlflow", "champion", "pctr_xgb")])
        return result

    def test_without_xgb_matches_old_annotation(self):
        """pctr_xgb@champion이 없으면 예전 annotation 값("6")과 같아 이 배포만으로는 재시작하지 않는다."""
        self.assertEqual(self.call("6", None), "6")

    def test_with_xgb_joins_both(self):
        self.assertEqual(self.call("6", "2"), "6,2")

    def test_no_control_model_is_none(self):
        self.assertIsNone(self.call(None, "2"))

    def test_describe_names_models(self):
        self.assertEqual(T.describe("6,2"), "pctr v6, pctr_xgb v2")
        self.assertEqual(T.describe("6"), "pctr v6, pctr_xgb 없음")
        self.assertEqual(T.describe(None), "버전 표시 없음")


class RestartOnTreatment(unittest.TestCase):
    run_restart = Restart.run_restart

    def test_new_treatment_model_restarts(self):
        """pctr는 그대로(6)이고 pctr_xgb champion만 생겨도(6,2) 재시작한다."""
        apps = self.run_restart("6,2", [deployment(annotation="6"), deployment(annotation="6,2")])
        body = apps.patch_namespaced_deployment.call_args.args[2]
        self.assertEqual(body["spec"]["template"]["metadata"]["annotations"][T.VERSION_ANNOTATION], "6,2")

    def test_old_challenger_annotation_restarts(self):
        """A/B 001(champion,challenger)의 annotation "6,5"는 pctr_xgb 버전이 아니다. 값이 달라 재시작한다."""
        apps = self.run_restart("6,2", [deployment(annotation="6,5"), deployment(annotation="6,2")])
        apps.patch_namespaced_deployment.assert_called_once()
