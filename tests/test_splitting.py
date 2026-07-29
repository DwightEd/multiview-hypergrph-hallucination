import unittest

from pipeline_helpers import split_grouped_indices


class SplitRawDataTest(unittest.TestCase):
    def test_responses_from_one_question_never_cross_splits(self):
        question_ids = [10, 10, 20, 20, 30, 30, 40, 40, 50, 50]

        splits = split_grouped_indices(
            question_ids, train_ratio=0.75, random_seed=42
        )

        train_questions = {question_ids[i] for i in splits["train"]}
        val_questions = {question_ids[i] for i in splits["val"]}
        test_questions = {question_ids[i] for i in splits["test_known"]}
        self.assertTrue(train_questions.isdisjoint(val_questions))
        self.assertTrue(train_questions.isdisjoint(test_questions))
        self.assertTrue(val_questions.isdisjoint(test_questions))

    def test_invalid_train_ratio_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "train_ratio"):
            split_grouped_indices([10, 20, 30], train_ratio=1.0, random_seed=42)


if __name__ == "__main__":
    unittest.main()
