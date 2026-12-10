"""피처 서빙: 공유 registry 적재 중 조회 정책을 실제 Feast로 검증한다."""
import copy
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import yaml
from feast import FeatureView, Field, FileSource
from feast.repo_config import RepoConfig
from feast.types import Float32
from feast.utils import _get_feature_views_to_use


class MaterializingServing(unittest.TestCase):
    def setUp(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "features/feast/feature_repo/feature_store.gcp.yaml"
        with patch.dict(os.environ, {
            "FEAST_REGISTRY_PATH": "gs://fixture/registry.pb",
            "GCP_PROJECT_ID": "fixture",
            "FEAST_BQ_TEMP_DATASET": "fixture",
            "VALKEY_HOST": "localhost",
        }):
            self.config = RepoConfig(**yaml.safe_load(os.path.expandvars(config_path.read_text(encoding="utf-8"))))
        self.view = FeatureView(
            name="fixture", entities=[], schema=[Field(name="value", dtype=Float32)],
            source=FileSource(path="/unused.parquet"),
        )
        self.states = type(self.view.state)

    def resolve(self, state: Any, enabled: bool) -> tuple[list[FeatureView], list[Any]]:
        view = copy.deepcopy(self.view)
        view.state = state
        registry = SimpleNamespace(
            serve_features_while_materializing=enabled,
            enable_online_versioning=False,
            get_any_feature_view=lambda *args: view,
        )
        return _get_feature_views_to_use(registry, "fixture", ["fixture:value"])

    def test_old_default_reproduces_materializing_failure(self) -> None:
        with self.assertRaisesRegex(ValueError, "MATERIALIZING"):
            self.resolve(self.states.MATERIALIZING, False)

    def test_config_allows_online_and_materializing_views(self) -> None:
        enabled = self.config.registry.serve_features_while_materializing
        self.assertIs(enabled, True)
        for state in (self.states.AVAILABLE_ONLINE, self.states.MATERIALIZING):
            with self.subTest(state=state):
                views, _ = self.resolve(state, enabled)
                self.assertEqual([view.name for view in views], ["fixture"])

    def test_config_does_not_allow_unavailable_views(self) -> None:
        for state in (self.states.CREATED, self.states.GENERATED):
            with self.subTest(state=state), self.assertRaises(ValueError):
                self.resolve(state, self.config.registry.serve_features_while_materializing)


if __name__ == "__main__":
    unittest.main()
