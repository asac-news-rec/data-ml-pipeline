"""네이버 수집 DAG의 공유 설정·최종 Pod·실행 인자 전달을 확인합니다."""

from contextlib import redirect_stdout
from datetime import timedelta
import ast
import inspect
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import textwrap
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from airflow.sdk import DAG
from airflow.models.dagbag import DagBag
from airflow.exceptions import TaskDeferred
from airflow.timetables.base import DataInterval, TimeRestriction
from airflow.timetables.trigger import CronTriggerTimetable
from airflow.serialization.serialized_objects import DagSerialization
from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
from jinja2 import UndefinedError
import pendulum


DAG_PATH = Path(__file__).resolve().parents[1] / "dags/collect_naver_news_postgres.py"
VARIABLES = {"news_collector_postgres_image": "example/collector:test", "generator_text_model": "test-model", "generator_temperature": "1.2"}


def load() -> tuple[DAG, KubernetesPodOperator, dict]:
    dag = runpy.run_path(str(DAG_PATH))["dag"]
    task = dag.get_task("collect_and_store")
    context = {"dag": dag, "run_id": "manual__same-run", "var": {"value": VARIABLES}, "dag_run": SimpleNamespace(start_date=pendulum.datetime(2026, 12, 8, 10, tz="Asia/Seoul"))}
    task.render_template_fields(context)
    return dag, task, context


class DagTests(unittest.TestCase):
    def test_schedule_and_isolation(self) -> None:
        dag, task, _ = load()
        self.assertEqual(dag.dag_id, "collect_naver_news_postgres")
        self.assertTrue(dag.is_paused_upon_creation)
        self.assertEqual(dag.max_active_runs, 1)
        self.assertFalse(dag.catchup)
        self.assertEqual(type(dag.timetable).__name__, "DeltaTriggerTimetable")
        self.assertEqual(task.upstream_task_ids, {"wait_for_collection"})
        self.assertEqual(dag.get_task("wait_for_collection").upstream_task_ids, {"plan_collection_time"})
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
        self.assertEqual(run.call_args.kwargs["timeout"], 1500)
        self.assertEqual(command[command.index("--workers") + 1], "1")
        self.assertEqual(command[command.index("--shutdown-grace-seconds") + 1], "180")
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


    def test_random_wait_is_at_least_thirty_minutes_and_stable_on_retry(self) -> None:
        dag, _, context = load()
        task = dag.get_task("plan_collection_time")
        task.render_template_fields(context)
        start = context["dag_run"].start_date
        targets = set()
        for i in range(20):
            arguments = {**task.op_kwargs, "run_id": f"test-run-{i}"}
            target = task.python_callable(**arguments)
            self.assertEqual(target, task.python_callable(**arguments))
            seconds = (pendulum.parse(target) - start).total_seconds()
            self.assertGreaterEqual(seconds, 30 * 60)
            self.assertLessEqual(seconds, 45 * 60)
            targets.add(target)
        self.assertGreater(len(targets), 1)
        for low, high in (("29", "45"), ("40", "30"), ("bad", "45")):
            with self.subTest(low=low, high=high), self.assertRaises(ValueError):
                task.python_callable(**{**task.op_kwargs, "minimum_minutes": low, "maximum_minutes": high})

    def test_wait_defers_without_creating_collector_pod(self) -> None:
        dag, _, context = load()
        context["dag_run"].start_date = pendulum.now("UTC")
        plan = dag.get_task("plan_collection_time")
        plan.render_template_fields(context)
        target = plan.python_callable(**plan.op_kwargs)
        ti = SimpleNamespace(xcom_pull=lambda **kwargs: target)
        wait = dag.get_task("wait_for_collection")
        wait.render_template_fields({**context, "ti": ti, "task_instance": ti})
        self.assertEqual(wait.target_time, target)
        with patch.object(KubernetesPodOperator, "execute") as create_pod:
            with self.assertRaises(TaskDeferred) as deferred:
                wait.execute(context={})
        create_pod.assert_not_called()
        self.assertEqual(type(deferred.exception.trigger).__name__, "DateTimeTrigger")

    def test_serialization_preserves_schedule_and_wait_graph(self) -> None:
        dag, _, _ = load()
        restored = DagSerialization.deserialize_dag(DagSerialization.serialize_dag(dag))
        self.assertEqual(type(restored.timetable).__name__, "DeltaTriggerTimetable")
        self.assertEqual(restored.max_active_runs, 1)
        self.assertEqual(restored.get_task("collect_and_store").upstream_task_ids, {"wait_for_collection"})

    def test_collection_controls_reach_cli_without_image_rebuild(self) -> None:
        variables = {**VARIABLES,
            "news_collector_max_articles": "180", "news_collector_time_budget_seconds": "900",
            "news_collector_max_attempts": "2", "news_collector_discard_previous_unfinished": "false",
            "news_collector_min_delay_seconds": "3", "news_collector_max_delay_seconds": "6",
            "news_collector_completed_retention_days": "10",
            "news_collector_workers": "4", "news_collector_shutdown_grace_seconds": "60",
        }
        dag = runpy.run_path(str(DAG_PATH))["dag"]
        task = dag.get_task("collect_and_store")
        task.render_template_fields({"dag": dag, "run_id": "test", "var": {"value": variables}})
        with patch("subprocess.run") as run:
            task.python_callable(**task.op_kwargs)
        command = run.call_args.args[0]
        expected = {"--max-articles": "180", "--time-budget-seconds": "900", "--max-attempts": "2",
                    "--discard-previous-unfinished": "false", "--min-delay": "3", "--max-delay": "6",
                    "--completed-retention-days": "10", "--workers": "4",
                    "--shutdown-grace-seconds": "60"}
        for flag, value in expected.items():
            self.assertEqual(command[command.index(flag) + 1], value)


    def test_dagbag_imports_without_errors(self) -> None:
        bag = DagBag(dag_folder=str(DAG_PATH), include_examples=False, safe_mode=False)
        self.assertFalse(bag.import_errors)
        self.assertIn("collect_naver_news_postgres", bag.dags)

    def test_invalid_concurrency_and_budget_fail_before_child_launch(self) -> None:
        _, task, _ = load()
        invalid = (
            {"workers": "0"}, {"workers": "9"}, {"workers": "1.5"},
            {"shutdown_grace_seconds": "0"}, {"shutdown_grace_seconds": "901"},
            {"shutdown_grace_seconds": "nan"}, {"time_budget_seconds": "0"},
            {"time_budget_seconds": "2701"},
        )
        for override in invalid:
            with self.subTest(override=override), patch("subprocess.run") as run:
                with self.assertRaises(ValueError):
                    task.python_callable(**{**task.op_kwargs, **override})
                run.assert_not_called()
        with patch("subprocess.run") as run:
            task.python_callable(**{**task.op_kwargs, "time_budget_seconds": "1980", "shutdown_grace_seconds": "900"})
        self.assertEqual(run.call_args.kwargs["timeout"], 3000)
        self.assertLessEqual(run.call_args.kwargs["timeout"] + task.startup_timeout_seconds,
                             task.execution_timeout.total_seconds())

    def test_callable_accepts_previous_keyword_payload_with_safe_defaults(self) -> None:
        _, task, _ = load()
        previous = {key: value for key, value in task.op_kwargs.items()
                    if key not in {"workers", "shutdown_grace_seconds"}}
        with patch("subprocess.run") as run:
            task.python_callable(**previous)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--workers") + 1], "1")
        self.assertEqual(command[command.index("--shutdown-grace-seconds") + 1], "180")

    def test_wrapper_timeout_is_logged_and_propagated(self) -> None:
        _, task, _ = load()
        output = io.StringIO()
        with redirect_stdout(output), patch("subprocess.run", side_effect=subprocess.TimeoutExpired("collector", 1500)):
            with self.assertRaises(subprocess.TimeoutExpired):
                task.python_callable(**task.op_kwargs)
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([event["event"] for event in events],
                         ["collector_wrapper_start", "collector_wrapper_timeout"])
        self.assertEqual(events[-1]["severity"], "ERROR")
        self.assertEqual(events[-1]["hard_timeout_seconds"], 1500)
        self.assertNotIn("command", events[-1])
        self.assertNotIn("environment", events[-1])

    def test_callable_source_runs_without_dag_module_globals(self) -> None:
        _, task, _ = load()
        tree = ast.parse(textwrap.dedent(inspect.getsource(task.python_callable)))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        function.decorator_list = []
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                     "<serialized-collector>", "exec"), namespace)
        with patch("subprocess.run") as run:
            namespace[function.name](**task.op_kwargs)
        self.assertEqual(run.call_args.kwargs["timeout"], 1500)
        self.assertIn("--workers", run.call_args.args[0])

    def test_timeout_kills_and_reaps_a_real_python_child(self) -> None:
        # 외부 API 대신 실제 자식을 실행하되 운영 상한을 테스트에서 0.5초로 축소합니다.
        _, task, _ = load()
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as temporary:
            pid_file = Path(temporary) / "child.pid"
            code = ("import os,pathlib,time; "
                    f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
                    "time.sleep(30)")

            def shortened_child(command, **kwargs):
                self.assertEqual(command[:3], [sys.executable, "-m", "generate.collect_naver"])
                self.assertEqual(kwargs["timeout"], 1500)
                return real_run([sys.executable, "-c", code], timeout=0.5,
                                check=True, cwd=temporary, capture_output=True)

            started = time.monotonic()
            with patch("subprocess.run", side_effect=shortened_child):
                with self.assertRaises(subprocess.TimeoutExpired):
                    task.python_callable(**task.op_kwargs)
            self.assertLess(time.monotonic() - started, 5)
            self.assertTrue(pid_file.exists())
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)


    def test_existing_cron_point_does_not_reuse_completed_logical_date(self) -> None:
        dag, _, _ = load()
        restored = DagSerialization.deserialize_dag(DagSerialization.serialize_dag(dag))
        timetable = restored.timetable
        previous = pendulum.datetime(2026, 12, 8, 9, 3, tz="Asia/Seoul")
        restriction = TimeRestriction(
            earliest=pendulum.datetime(2026, 12, 7, tz="Asia/Seoul"), latest=None, catchup=False,
        )
        # 운영에 사용하던 실제 cron timetable로 09:03의 지점 구간을 재현합니다.
        legacy = CronTriggerTimetable("3,17,34,52 * * * *", timezone="Asia/Seoul")
        with patch("airflow.timetables.trigger.utcnow", return_value=previous):
            legacy_run = legacy.next_dagrun_info(last_automated_data_interval=None, restriction=restriction)
        self.assertEqual(legacy_run.data_interval, DataInterval.exact(previous))
        now = previous.add(minutes=40)
        with patch("airflow.timetables.trigger.utcnow", return_value=now):
            first = timetable.next_dagrun_info(
                last_automated_data_interval=legacy_run.data_interval, restriction=restriction,
            )
        self.assertIsNotNone(first)
        self.assertGreater(first.logical_date, previous)
        self.assertEqual(first.run_after, now)
        self.assertEqual(first.data_interval.start, first.data_interval.end)
        # 첫 실행 완료 후에도 이전 실행의 논리 시각을 재사용하지 않습니다.
        with patch("airflow.timetables.trigger.utcnow", return_value=now.add(minutes=50)):
            second = timetable.next_dagrun_info(
                last_automated_data_interval=first.data_interval, restriction=restriction,
            )
        self.assertGreater(second.logical_date, first.logical_date)
        # 짧게 실패한 회차도 기반 트리거가 30분보다 촘촘하게 반복되지 않습니다.
        with patch("airflow.timetables.trigger.utcnow", return_value=now.add(minutes=5)):
            early = timetable.next_dagrun_info(
                last_automated_data_interval=first.data_interval, restriction=restriction,
            )
        self.assertGreaterEqual(early.run_after - first.run_after, timedelta(minutes=30))


if __name__ == "__main__":
    unittest.main()
