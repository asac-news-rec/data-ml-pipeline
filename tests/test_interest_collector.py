"""수집 DAG를 실제 Airflow provider로 import해 수동 실행 및 Pod 계약을 검증합니다."""
import importlib.util
import unittest
from pathlib import Path

try:
    import yaml
    from airflow.sdk.exceptions import ParamValidationError
except ImportError as exc:
    raise unittest.SkipTest(f"Airflow 3 검증 환경이 필요합니다: {exc}")

ROOT = Path(__file__).resolve().parents[1]


class InterestCollectorTest(unittest.TestCase):
    def test_dag_and_pod_contract(self) -> None:
        spec = importlib.util.spec_from_file_location("collect_interest_readers", ROOT / "dags/collect_interest_readers.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        dag = module.dag
        task = dag.get_task("collect")
        self.assertEqual(dag.max_active_runs, 1)
        self.assertTrue(dag.is_paused_upon_creation)
        self.assertEqual(type(dag.timetable).__name__, "NullTimetable")
        self.assertEqual(task.retries, 0)
        self.assertFalse(task.cmds)
        self.assertFalse(task.arguments)
        self.assertFalse(task.do_xcom_push)
        self.assertTrue(task.reattach_on_restart)
        self.assertEqual(task.schedule_timeout_seconds, 600)
        self.assertEqual(task.startup_timeout_seconds, 600)
        self.assertEqual(task.active_deadline_seconds, 93000)
        self.assertEqual(task.execution_timeout.total_seconds(), 93600)
        self.assertEqual(task.termination_grace_period, 60)
        self.assertEqual(dag.params["duration_seconds"], 3600)
        with self.assertRaises(ParamValidationError):
            dag.params["duration_seconds"] = 1
        dag.params["duration_seconds"] = 86400
        pod = yaml.safe_load(Path(task.pod_template_file).read_text())
        self.assertEqual(pod["spec"]["restartPolicy"], "Never")
        self.assertFalse(pod["spec"]["automountServiceAccountToken"])
        self.assertEqual(pod["spec"]["serviceAccountName"], "behavior-collector")
        container = pod["spec"]["containers"][0]
        self.assertTrue(container["securityContext"]["readOnlyRootFilesystem"])
        self.assertNotIn("command", container)
        self.assertEqual(pod["spec"]["volumes"][1]["secret"]["defaultMode"], 0o440)


if __name__ == "__main__":
    unittest.main()
