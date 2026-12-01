"""실제 DAG의 날짜·모델·temperature·Pod 설정을 외부 서비스 없이 검증합니다."""

from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pendulum
import yaml
from jinja2 import UndefinedError


ROOT = Path(__file__).resolve().parents[1]
DAG_MODULE = runpy.run_path(str(ROOT / "dags/generate_news.py"))
DAG = DAG_MODULE["dag"]
TASK = DAG.get_task("generate_and_store")
VARIABLES = {
    "generator_text_model": "test-provider/text-model",
    "generator_image_model": "test-provider/image-model",
    "generator_temperature": "1.2",
}


class NewsGenerationDagTests(unittest.TestCase):
    def render(self, **extra):
        context = {
            "dag": DAG,
            "dag_run": SimpleNamespace(run_after=pendulum.datetime(2026, 11, 20, 16, tz="UTC")),
            "run_id": "manual__same-run",
            "var": {"value": VARIABLES},
            **extra,
        }
        return TASK.render_template(TASK.arguments, context)

    def argument(self, arguments, name):
        return arguments[arguments.index(name) + 1]

    def test_scheduled_interval_takes_precedence(self):
        arguments = self.render(data_interval_end=pendulum.datetime(2026, 11, 19, 16, tz="UTC"))
        self.assertEqual(self.argument(arguments, "--date"), "2026-11-20")

    def test_manual_null_interval_uses_run_after(self):
        arguments = self.render(data_interval_end=None)
        self.assertEqual(self.argument(arguments, "--date"), "2026-11-21")

    def test_manual_missing_interval_uses_run_after(self):
        arguments = self.render()
        self.assertEqual(self.argument(arguments, "--date"), "2026-11-21")

    def test_manual_korean_midnight_boundary(self):
        for hour, minute, expected in [(14, 59, "2026-11-20"), (15, 0, "2026-11-21")]:
            with self.subTest(hour=hour, minute=minute):
                arguments = self.render(dag_run=SimpleNamespace(
                    run_after=pendulum.datetime(2026, 11, 20, hour, minute, tz="UTC")
                ))
                self.assertEqual(self.argument(arguments, "--date"), expected)

    def test_same_run_retry_or_clear_keeps_date_and_id(self):
        first = self.render()
        repeated = self.render()
        self.assertEqual(self.argument(first, "--date"), self.argument(repeated, "--date"))
        self.assertEqual(self.argument(first, "--run-id"), "generate_news:manual__same-run")
        self.assertEqual(self.argument(first, "--run-id"), self.argument(repeated, "--run-id"))
        another_run = self.render(run_id="manual__another-run")
        self.assertNotEqual(self.argument(first, "--run-id"), self.argument(another_run, "--run-id"))

    def test_image_changes_with_variable_without_modifying_dag(self) -> None:
        template = TASK.image
        for version in ("v1", "v2"):
            image = "registry.example/news-generator:" + version
            with self.subTest(version=version):
                rendered = TASK.render_template(
                    TASK.image, {"var": {"value": {"generator_work_image": image}}}
                )
                self.assertEqual(rendered, image)
        self.assertEqual(TASK.image, template)

    def test_missing_image_variable_fails_before_pod_creation(self) -> None:
        with self.assertRaises(UndefinedError):
            TASK.render_template(TASK.image, {"var": {"value": {}}})

    def test_models_and_temperature_change_with_variables(self) -> None:
        for suffix, temperature in [("a", "0"), ("b", "1.2"), ("c", "2")]:
            variables = {
                "generator_text_model": f"test-provider/text-{suffix}",
                "generator_image_model": f"test-provider/image-{suffix}",
                "generator_temperature": temperature,
            }
            with self.subTest(temperature=temperature):
                arguments = self.render(var={"value": variables})
                self.assertEqual(self.argument(arguments, "--text-model"), variables["generator_text_model"])
                self.assertEqual(self.argument(arguments, "--image-model"), variables["generator_image_model"])
                self.assertEqual(self.argument(arguments, "--temperature"), temperature)

    def test_missing_generation_setting_fails_before_pod_creation(self) -> None:
        for name in VARIABLES:
            variables = {key: value for key, value in VARIABLES.items() if key != name}
            with self.subTest(variable=name), self.assertRaises(UndefinedError):
                self.render(var={"value": variables})

    def test_image_owned_by_operator_and_template_path_exists(self) -> None:
        module = runpy.run_path(str(ROOT / "dags/generate_news.py"))
        task = module["dag"].get_task("generate_and_store")
        image = "registry.example/news-generator:tested"
        task.render_template_fields({
            "dag": module["dag"],
            "dag_run": SimpleNamespace(run_after=pendulum.datetime(2026, 11, 20, 16, tz="UTC")),
            "run_id": "manual__same-run",
            "var": {"value": {**VARIABLES, "generator_work_image": image}},
        })
        template = Path(task.pod_template_file)
        self.assertTrue(template.is_file())
        pod = yaml.safe_load(template.read_text())
        base = next(c for c in pod["spec"]["containers"] if c["name"] == "base")
        self.assertNotIn("image", base)
        self.assertEqual(pod["metadata"]["namespace"], task.namespace)
        # 실제 클러스터 연결 없이 provider가 구성하는 최종 Pod를 확인합니다.
        with patch.object(type(task), "hook", MagicMock(is_in_cluster=True)):
            built = task.build_pod_request_obj()
        self.assertEqual(built.spec.containers[0].image, image)
        arguments = built.spec.containers[0].args
        self.assertEqual(self.argument(arguments, "--text-model"), VARIABLES["generator_text_model"])
        self.assertEqual(self.argument(arguments, "--image-model"), VARIABLES["generator_image_model"])
        self.assertEqual(self.argument(arguments, "--temperature"), VARIABLES["generator_temperature"])
        self.assertEqual(built.spec.service_account_name, "airflow-task")
        self.assertEqual(built.spec.volumes[0].persistent_volume_claim.claim_name, "news-output")
        self.assertEqual(built.spec.containers[0].volume_mounts[0].mount_path, "/mnt/news-output")


if __name__ == "__main__":
    unittest.main()
