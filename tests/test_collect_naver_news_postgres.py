"""네이버 수집 DAG의 공유 설정·최종 Pod·실행 인자 전달을 확인합니다."""

from pathlib import Path
import runpy
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

from airflow.sdk import DAG
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from croniter import croniter
from jinja2 import UndefinedError
import pendulum


DAG_PATH = Path(__file__).resolve().parents[1] / "dags/collect_naver_news_postgres.py"
VARIABLES = {"news_collector_postgres_image": "example/collector:test", "generator_text_model": "test-model", "generator_temperature": "1.2"}


def load() -> tuple[DAG, KubernetesPodOperator, dict]:
    dag = runpy.run_path(str(DAG_PATH))["dag"]
    task = dag.get_task("collect_and_store")
    context = {"dag": dag, "run_id": "manual__same-run", "var": {"value": VARIABLES}}
    task.render_template_fields(context)
    return dag, task, context


class DagTests(unittest.TestCase):
    def test_schedule_and_isolation(self) -> None:
        dag, task, _ = load()
        self.assertEqual(dag.dag_id, "collect_naver_news_postgres")
        self.assertTrue(dag.is_paused_upon_creation)
        self.assertEqual(dag.max_active_runs, 1)
        self.assertFalse(dag.catchup)
        schedule = croniter(dag.schedule, pendulum.datetime(2026, 12, 7, 10, tz="Asia/Seoul"))
        self.assertEqual([schedule.get_next(pendulum.DateTime).strftime("%H:%M") for _ in range(5)], ["10:03", "10:17", "10:34", "10:52", "11:03"])
        self.assertEqual(task.op_kwargs["run_id"], "collect_naver_news_postgres:manual__same-run")

    def test_serialized_task_builds_pod_without_any_pvc(self) -> None:
        _, task, context = load()
        with patch.object(KubernetesPodOperator, "execute", return_value=None):
            task.execute(context=context)
        with patch.object(type(task), "hook", MagicMock(is_in_cluster=True)):
            pod = task.build_pod_request_obj()
        self.assertFalse(any(volume.persistent_volume_claim for volume in (pod.spec.volumes or [])))
        self.assertFalse(pod.spec.containers[0].volume_mounts)
        self.assertIsNone(task.pod_template_file)
        self.assertEqual(pod.spec.service_account_name, "airflow-task")
        self.assertEqual(pod.spec.containers[0].image, VARIABLES["news_collector_postgres_image"])
        environment = {env.name: env.value for env in pod.spec.containers[0].env}
        self.assertIn("OPENROUTER_API_KEY_SECRET", environment)
        self.assertIn("PGPASSWORD_SECRET", environment)
        self.assertNotIn("PGPASSWORD", environment)
        self.assertFalse(task.do_xcom_push)

    def test_function_executes_new_module_and_propagates_failure(self) -> None:
        _, task, _ = load()
        with patch("subprocess.run") as run:
            task.python_callable(**task.op_kwargs)
        command = run.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, "-m", "generate.collect_naver"])
        self.assertNotIn("--output-root", command)
        self.assertNotIn("--write-db", command)
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.kwargs["cwd"], "/app")
        with patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, command)), self.assertRaises(subprocess.CalledProcessError):
            task.python_callable(**task.op_kwargs)

    def test_missing_runtime_variable_fails_before_pod_creation(self) -> None:
        for name in VARIABLES:
            with self.subTest(variable=name):
                dag = runpy.run_path(str(DAG_PATH))["dag"]
                variables = {key: value for key, value in VARIABLES.items() if key != name}
                with self.assertRaises(UndefinedError):
                    dag.get_task("collect_and_store").render_template_fields({
                        "dag": dag, "run_id": "test", "var": {"value": variables},
                    })

    def test_runtime_changes_reach_image_and_cli_without_source_change(self) -> None:
        for suffix, temperature in (("a", "0"), ("b", "1.2"), ("c", "2")):
            with self.subTest(temperature=temperature):
                variables = {
                    "news_collector_postgres_image": f"example/collector:{suffix}",
                    "generator_text_model": f"test-provider/shared-model-{suffix}",
                    "generator_temperature": temperature,
                }
                dag = runpy.run_path(str(DAG_PATH))["dag"]
                task = dag.get_task("collect_and_store")
                task.render_template_fields({"dag": dag, "run_id": "test", "var": {"value": variables}})
                with patch("subprocess.run") as run:
                    task.python_callable(**task.op_kwargs)
                command = run.call_args.args[0]
                self.assertEqual(task.image, variables["news_collector_postgres_image"])
                self.assertEqual(command[command.index("--text-model") + 1], variables["generator_text_model"])
                self.assertEqual(command[command.index("--temperature") + 1], temperature)


if __name__ == "__main__":
    unittest.main()
