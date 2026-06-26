import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from helpers import backend_available
from qlearn import VariationalQuantumClassifier
from qlearn._hf import _require_huggingface_hub


HAS_PENNYLANE = backend_available("pennylane")


def simple_classifier_dataset():
    data = pd.DataFrame(
        {
            "feature1": [0.0, 1.0, 0.0],
            "feature2": [0.0, 0.0, 1.0],
            "label": ["a", "b", "a"],
        }
    )
    return data[["feature1", "feature2"]], data[["label"]]


@unittest.skipUnless(HAS_PENNYLANE, "pennylane backend not available")
class TestVariationalQuantumClassifierPretrained(unittest.TestCase):
    def trained_model(self):
        features, labels = simple_classifier_dataset()
        model = VariationalQuantumClassifier()
        model.fit(features, labels, params=np.zeros((2, 3)), epochs=0)
        return model, features

    def test_save_pretrained_and_from_pretrained_round_trip(self):
        model, features = self.trained_model()
        expected_predictions = model.predict(features)
        expected_probabilities = model.predict_proba(features)

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_path = model.save_pretrained(tmp_dir)
            loaded = VariationalQuantumClassifier.from_pretrained(tmp_dir)

            self.assertEqual(save_path, Path(tmp_dir))
            np.testing.assert_array_equal(loaded.predict(features), expected_predictions)
            np.testing.assert_allclose(
                loaded.predict_proba(features),
                expected_probabilities,
            )

    def test_save_pretrained_creates_expected_artifacts(self):
        model, _ = self.trained_model()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            save_path = Path(tmp_dir)

            for file_name in (
                "config.json",
                "weights.npz",
                "metadata.json",
                "README.md",
            ):
                self.assertTrue((save_path / file_name).is_file())

            with (save_path / "config.json").open("r", encoding="utf-8") as handle:
                config = json.load(handle)

            self.assertEqual(config["schema_version"], 1)
            self.assertEqual(config["model_class"], "VariationalQuantumClassifier")
            self.assertEqual(config["backend"], "pennylane")

    def test_from_pretrained_fails_when_required_file_is_missing(self):
        model, _ = self.trained_model()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)
            Path(tmp_dir, "weights.npz").unlink()

            with self.assertRaises(FileNotFoundError) as exc:
                VariationalQuantumClassifier.from_pretrained(tmp_dir)

        self.assertIn("weights.npz", str(exc.exception))

    def test_push_to_hub_uses_huggingface_api_without_network(self):
        model, _ = self.trained_model()

        class FakeApi:
            instances = []

            def __init__(self):
                self.created_repos = []
                self.uploads = []
                self.instances.append(self)

            def create_repo(self, **kwargs):
                self.created_repos.append(kwargs)

            def upload_folder(self, **kwargs):
                folder_path = Path(kwargs["folder_path"])
                self.uploads.append(kwargs)
                self.assert_artifacts_exist(folder_path)
                return {
                    "repo_id": kwargs["repo_id"],
                    "commit_message": kwargs["commit_message"],
                }

            @staticmethod
            def assert_artifacts_exist(folder_path):
                for file_name in (
                    "config.json",
                    "weights.npz",
                    "metadata.json",
                    "README.md",
                ):
                    if not (folder_path / file_name).is_file():
                        raise AssertionError(f"Missing uploaded artifact {file_name}")

        with mock.patch(
            "qlearn._hf._require_huggingface_hub",
            return_value=(FakeApi, None),
        ):
            result = model.push_to_hub(
                "KUQCI/unit-test",
                private=True,
                commit_message="test upload",
                token="secret",
            )

        api = FakeApi.instances[0]
        self.assertEqual(result["repo_id"], "KUQCI/unit-test")
        self.assertEqual(api.created_repos[0]["repo_id"], "KUQCI/unit-test")
        self.assertTrue(api.created_repos[0]["private"])
        self.assertEqual(api.uploads[0]["commit_message"], "test upload")

    def test_from_pretrained_can_use_snapshot_download(self):
        model, features = self.trained_model()

        with tempfile.TemporaryDirectory() as tmp_dir:
            model.save_pretrained(tmp_dir)

            def fake_snapshot_download(**kwargs):
                self.assertEqual(kwargs["repo_id"], "KUQCI/unit-test")
                self.assertEqual(kwargs["revision"], "main")
                self.assertTrue(kwargs["local_files_only"])
                return tmp_dir

            with mock.patch(
                "qlearn._hf._require_huggingface_hub",
                return_value=(None, fake_snapshot_download),
            ):
                loaded = VariationalQuantumClassifier.from_pretrained(
                    "KUQCI/unit-test",
                    revision="main",
                    local_files_only=True,
                )

            np.testing.assert_array_equal(
                loaded.predict(features),
                model.predict(features),
            )


class TestHuggingFaceHubOptionalDependency(unittest.TestCase):
    def test_missing_huggingface_hub_error_is_clear(self):
        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "huggingface_hub":
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded_import):
            with self.assertRaises(ImportError) as exc:
                _require_huggingface_hub()

        self.assertIn("pip install quantum-learn[hf]", str(exc.exception))


if __name__ == "__main__":
    unittest.main()
