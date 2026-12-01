"""실제 Airflow·Kubernetes provider에서 DAG와 Pod 생성 요청을 검증합니다."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pendulum
from airflow.timetables.interval import CronDataIntervalTimetable


ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "dags" / "build_news_rakings_airflow.py"))
DAG = MODULE["dag"]
TASK = DAG.get_task("aggregate_and_store")


class RankingDagTests(unittest.TestCase):
    def test_fixed_five_minute_schedule_and_no_overlap(self) -> None:
        self.assertIsInstance(DAG.timetable, CronDataIntervalTimetable)
        self.assertEqual(DAG.timetable.serialize()["expression"], "*/5 * * * *")
        self.assertFalse(DAG.catchup)
        self.assertEqual(DAG.max_active_runs, 1)

    def test_scheduled_snapshot_and_retry_are_identical(self) -> None:
        context = {"data_interval_end": pendulum.datetime(2026, 11, 30, 7, 10, tz="UTC"),
                   "dag_run": SimpleNamespace(run_after=pendulum.datetime(2026, 11, 30, 7, 12, tz="UTC"))}
        first = TASK.render_template(TASK.arguments, context)
        second = TASK.render_template(TASK.arguments, context)
        self.assertEqual(first, ["--snapshot-at", "2026-11-30T07:10:00+00:00"])
        self.assertEqual(first, second)

    def test_manual_run_without_interval_floors_stable_run_after(self) -> None:
        context = {"data_interval_end": None,
                   "dag_run": SimpleNamespace(run_after=pendulum.datetime(2026, 11, 30, 7, 13, 59, tz="UTC"))}
        self.assertEqual(TASK.render_template(TASK.arguments, context),
                         ["--snapshot-at", "2026-11-30T07:10:00+00:00"])

    def test_actual_operator_builds_expected_pod(self) -> None:
        module = runpy.run_path(str(ROOT / "dags" / "build_news_rakings_airflow.py"))
        task = module["dag"].get_task("aggregate_and_store")
        context = {
            "data_interval_end": pendulum.datetime(2026, 11, 30, 7, 10, tz="UTC"),
            "dag_run": SimpleNamespace(run_after=pendulum.datetime(2026, 11, 30, 7, 12, tz="UTC")),
            "var": {"value": {
                "ranking_work_image": "registry.example/news-ranking:tested",
                "ranking_db_user": "ranking_writer",
                "ranking_db_password_secret": "projects/example/secrets/ranking-password/versions/latest",
            }},
        }
        task.render_template_fields(context)
        with patch.object(type(task), "hook", MagicMock(is_in_cluster=True)):
            pod = task.build_pod_request_obj()
        self.assertEqual(pod.metadata.namespace, "airflow")
        self.assertEqual(pod.spec.service_account_name, "airflow-task")
        base = pod.spec.containers[0]
        self.assertEqual(base.image, "registry.example/news-ranking:tested")
        self.assertEqual(base.command, ["python", "-m", "ranking.build_news_rankings"])
        self.assertEqual(base.args, ["--snapshot-at", "2026-11-30T07:10:00+00:00"])
        env = {item.name: item.value for item in base.env}
        self.assertEqual(env["PGHOST"], "cloud-sql-proxy")
        self.assertEqual(env["PGDATABASE"], "newsdb")
        self.assertEqual(env["PGUSER"], "ranking_writer")
        self.assertNotIn("PGPASSWORD", env)
        self.assertEqual(env["PGPASSWORD_SECRET"],
                         "projects/example/secrets/ranking-password/versions/latest")
        self.assertTrue(all("{{" not in value for value in env.values()))
        self.assertTrue(module["POD_TEMPLATE_FILE"].is_file())
        self.assertEqual(base.resources.requests["cpu"], "100m")
        self.assertEqual(base.resources.requests["memory"], "128Mi")
        self.assertEqual(base.resources.limits, {"cpu": "500m", "memory": "256Mi"})


if __name__ == "__main__":
    unittest.main()
