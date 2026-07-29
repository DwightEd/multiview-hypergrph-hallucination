import unittest

from pipeline_helpers import tokenize_prompt_and_answer


class _Tokenized:
    def __init__(self, input_ids):
        self.input_ids = input_ids


class _RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, add_special_tokens=True):
        self.calls.append((text, add_special_tokens))
        prefix = [101] if add_special_tokens else []
        return _Tokenized(prefix + [ord(char) for char in text])


class TokenizePromptAndAnswerTest(unittest.TestCase):
    def test_prompt_and_answer_are_always_kept_separate(self):
        tokenizer = _RecordingTokenizer()

        prompt_ids, answer_ids = tokenize_prompt_and_answer(
            tokenizer, "Q: capital?\nA:", "Paris"
        )

        self.assertEqual(prompt_ids[0], 101)
        self.assertEqual(answer_ids, [ord(char) for char in "Paris"])
        self.assertEqual(
            tokenizer.calls,
            [("Q: capital?\nA:", True), ("Paris", False)],
        )

    def test_empty_answer_is_rejected(self):
        tokenizer = _RecordingTokenizer()

        with self.assertRaisesRegex(ValueError, "empty"):
            tokenize_prompt_and_answer(tokenizer, "Q: capital?\nA:", "  ")


if __name__ == "__main__":
    unittest.main()
