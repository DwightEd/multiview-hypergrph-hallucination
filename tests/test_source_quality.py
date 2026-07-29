from pathlib import Path
import re
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class SourceQualityTest(unittest.TestCase):
    def test_python_sources_do_not_contain_machine_specific_absolute_paths(self):
        forbidden = re.compile(
            r"/(?:share/)?home/|/model_path/|[\"'][A-Za-z]:\\\\"
        )
        violations = []

        for path in REPOSITORY_ROOT.rglob("*.py"):
            if ".git" in path.parts or path == Path(__file__).resolve():
                continue
            for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if forbidden.search(line):
                    violations.append(
                        f"{path.relative_to(REPOSITORY_ROOT)}:{line_number}"
                    )

        self.assertEqual(violations, [])

    def test_main_entry_point_exposes_portable_path_overrides(self):
        source = (REPOSITORY_ROOT / "run_MVHTR_layer.py").read_text(
            encoding="utf-8"
        )

        for argument in (
            "--model_path",
            "--bleurt_model_path",
            "--dataset_path",
            "--work_dir",
        ):
            with self.subTest(argument=argument):
                self.assertIn(argument, source)

    def test_launcher_forwards_each_run_seed(self):
        source = (REPOSITORY_ROOT / "run_MVHTR_layer.sh").read_text(
            encoding="utf-8"
        )

        self.assertIn('--seeds "${seed}"', source)

    def test_saved_best_model_is_selected_with_validation_auroc(self):
        source = (REPOSITORY_ROOT / "run_MVHTR_layer.py").read_text(
            encoding="utf-8"
        )

        self.assertIn("if res.val_auroc > best_val_auroc:", source)
        self.assertNotIn("if res.test_auroc > best_test_auroc:", source)

    def test_deterministic_cudnn_does_not_enable_benchmark_mode(self):
        source = (REPOSITORY_ROOT / "utils.py").read_text(encoding="utf-8")

        self.assertIn("torch.backends.cudnn.deterministic = True", source)
        self.assertIn("torch.backends.cudnn.benchmark = False", source)

    def test_roc_threshold_comparisons_match_sklearn_semantics(self):
        source = (REPOSITORY_ROOT / "utils.py").read_text(encoding="utf-8")

        self.assertNotIn("(y_scores > threshold)", source)
        self.assertNotIn("(y_scores > acc_threshold)", source)
        self.assertNotIn("(y_scores > best_threshold)", source)

    def test_reproduction_scripts_use_the_shared_project_paths(self):
        violations = []
        reproduction_dir = REPOSITORY_ROOT / "复现方法"

        for path in reproduction_dir.glob("*.py"):
            source = path.read_text(encoding="utf-8")
            if '"./gnn_dataset"' in source or '"./gnn_svd"' in source:
                violations.append(path.name)

        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
