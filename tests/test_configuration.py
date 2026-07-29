import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from project_config import ExperimentPaths, resolve_model_source


class ExperimentPathsTest(unittest.TestCase):
    def test_all_artifact_directories_are_derived_from_work_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = ExperimentPaths.from_work_dir(directory)
            root = Path(directory)

            self.assertEqual(paths.data_dir, root / "dataset")
            self.assertEqual(
                paths.cache_dir, root / "MVHTR_hidden_attention_data"
            )
            self.assertEqual(
                paths.feature_cache_dir,
                root / "MVHTR_hidden_attention_data" / "v2",
            )
            self.assertEqual(paths.svd_dir, root / "svd")
            self.assertEqual(paths.result_dir, root / "MVHTR_result")
            self.assertEqual(
                paths.ablation_result_dir, root / "MVHTR_ablation_result"
            )


class ResolveModelSourceTest(unittest.TestCase):
    def test_cli_override_has_highest_priority(self):
        with patch.dict(
            os.environ, {"MVHTR_MODEL_LLAMA_3_1_8B": "/env/model"}, clear=False
        ):
            source = resolve_model_source(
                "Llama-3.1-8B", cli_override="/cli/model"
            )

        self.assertEqual(source, "/cli/model")

    def test_environment_override_is_supported(self):
        with patch.dict(
            os.environ, {"MVHTR_MODEL_LLAMA_3_1_8B": "/env/model"}, clear=False
        ):
            source = resolve_model_source("Llama-3.1-8B")

        self.assertEqual(source, "/env/model")

    def test_known_model_falls_back_to_portable_hugging_face_id(self):
        with patch.dict(os.environ, {}, clear=True):
            source = resolve_model_source("Llama-3.1-8B")

        self.assertEqual(source, "meta-llama/Llama-3.1-8B")

    def test_unknown_model_requires_an_explicit_source(self):
        with self.assertRaisesRegex(ValueError, "--model_path"):
            resolve_model_source("unregistered-model")


if __name__ == "__main__":
    unittest.main()
