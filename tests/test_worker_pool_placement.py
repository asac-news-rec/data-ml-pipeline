"""매시 DAG의 작업 Pod가 고정 노드가 아니라 worker 풀에 뜨는지 확인한다(infra #115)."""
import importlib.util
import unittest
from pathlib import Path

try:
    from airflow.providers.cncf.kubernetes.operators.pod import KubernetesPodOperator
except ImportError as exc:
    raise unittest.SkipTest(f"airflow가 없다: {exc}")

DAGS = Path(__file__).resolve().parents[1] / "dags"
# DAG 파일 → worker 풀에 올려야 하는 KubernetesPodOperator task_id
WORKER_TASKS = {
    "embed_articles": ["embed_articles"],
    "materialize_feast": ["materialize", "export_candidates"],
    "load_raw": ["load_raw"],
    "clean_events": ["clean_events"],
    "build_feast_sources": ["build_feast_sources"],
    "simulate_readers": ["simulate_readers"],
}


def load(name):
    spec = importlib.util.spec_from_file_location(f"placement_{name}", DAGS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.dag


class WorkerPoolPlacement(unittest.TestCase):
    def test_every_pod_task_runs_on_worker_pool(self):
        for name, task_ids in WORKER_TASKS.items():
            dag = load(name)
            pod_tasks = sorted(t.task_id for t in dag.tasks if isinstance(t, KubernetesPodOperator))
            self.assertEqual(pod_tasks, sorted(task_ids), name)
            for task_id in task_ids:
                with self.subTest(dag=name, task=task_id):
                    task = dag.get_task(task_id)
                    self.assertEqual(task.node_selector, {"pool": "worker"})
                    self.assertEqual(
                        [(t.key, t.operator, t.value, t.effect) for t in task.tolerations],
                        [("workload", "Equal", "worker", "NoSchedule")])
                    self.assertEqual(task.startup_timeout_seconds, 600)


if __name__ == "__main__":
    unittest.main()
