"""Offline regression tests for the native reliability-estimation path.

Stub only model, data-loader and diagnostic dependencies; execute the real
multi_source_weight_est, semantic grouping, and iterative voting code.
"""
import contextlib
import importlib.util
import io
from fractions import Fraction
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import scipy.stats  # initialize SciPy before lightweight model-import stubs


ROOT = Path(__file__).resolve().parents[1]
IDK = "i don't know"


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


def _unavailable(*args, **kwargs):
    raise AssertionError("Model or external dependency must not be invoked")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_native_modules():
    # The evaluator imports CUDA/model packages at module scope. Keep these
    # stubs scoped to imports; exercise the original numerical logic.
    functional = _module("torch.nn.functional")
    nn = _module("torch.nn", functional=functional)
    torch = _module("torch", nn=nn)
    stubs = {
        "torch": torch,
        "torch.nn": nn,
        "torch.nn.functional": functional,
        "transformers": _module(
            "transformers",
            BartTokenizer=_unavailable,
            BartForConditionalGeneration=_unavailable,
            AutoModelForSequenceClassification=_unavailable,
            AutoTokenizer=_unavailable,
        ),
        "Alignscore.alignscore": _module(
            "Alignscore.alignscore", AlignScore=_unavailable
        ),
        "tqdm": _module("tqdm", tqdm=lambda items, **kwargs: items),
        "src.utils": _module(
            "src.utils",
            inference=lambda pipeline, loader, **kwargs: pipeline(loader),
            em_score=lambda *args, **kwargs: 0.0,
            eval_misalignment=lambda **kwargs: {},
            extract_ctx_from_formatted_ctx=lambda value: value,
        ),
        "src.contriever_dataset": _module(
            "src.contriever_dataset",
            dataloader=lambda records, **kwargs: records,
        ),
    }
    with patch.dict(sys.modules, stubs):
        reliability = _load(
            "src.reliability_utils", ROOT / "src/reliability_utils.py"
        )
        sys.modules["src.reliability_utils"] = reliability
        pipeline = _load("ra_rag_utils", ROOT / "ra_rag_utils.py")
    return reliability, pipeline


RELIABILITY, PIPELINE = _load_native_modules()


class FakeEntailment:
    """Deterministic equivalent paraphrases; different classes contradict."""

    aliases = {
        "new york": "new york",
        "nyc": "new york",
        "london": "london",
        "london uk": "london",
    }

    def check_implication(self, a, b, question):
        return 2 if self.aliases.get(a, a) == self.aliases.get(b, b) else 0


def _run_pipeline(rows):
    """Rows are questions; columns are source-specific answer strings."""
    num_src = len(rows[0])
    n = len(rows)
    questions = [f"test question {i}" for i in range(n)]
    input_data = {}
    for source, answers in enumerate(zip(*rows)):
        input_data[f"s_{source}"] = dict(
            total_ctxs=[
                [{"content": questions[i]}, {"content": ans}]
                for i, ans in enumerate(answers)
            ],
            total_gt=[["unused"]] * n,
            total_target_answers=[["unused"]] * n,
            total_is_fact=[True] * n,
            total_hasanswer_top_k=[True] * n,
            total_questions=questions,
        )

    with (
        patch.object(PIPELINE, "EntailmentDeberta", FakeEntailment),
        patch.object(
            PIPELINE,
            "convert_to_valid_answer",
            side_effect=lambda outputs, *args, **kwargs: (
                outputs, [1.0] * len(outputs), []
            ),
        ),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        return PIPELINE.multi_source_weight_est(
            pipeline=lambda loader: [record[1]["content"] for record in loader],
            model_config=dict(temperature=0, max_new_tokens=1, do_sample=False),
            multi_src_est_rag_dataset=input_data,
            batch_size=1,
            num_src=num_src,
            max_iter=8,
            tol=1e-12,
            filtering_method="align_score",
            src_reliabilities=[0.5] * num_src,
        )


def _no_abstention_oracle(rows, num_src, iterations):
    """Independent exact weighted-vote oracle for complete observations."""
    weights = [Fraction(1)] * num_src
    for _ in range(iterations):
        estimated = []
        for row in rows:
            order = list(dict.fromkeys(row))
            winner = max(
                order,
                key=lambda answer: sum(
                    weights[i] for i, a in enumerate(row) if a == answer
                ),
            )
            estimated.append(winner)
        rel = [
            Fraction(sum(row[i] == gold for row, gold in zip(rows, estimated)),
                     len(rows))
            for i in range(num_src)
        ]
        weights = [num_src * r - 1 for r in rel]
    return np.array([float(x) for x in weights]), np.array([float(x) for x in rel])


class ReliabilityEstimationTests(unittest.TestCase):
    def test_pipeline_uses_semantic_clusters(self):
        weights, reliabilities = _run_pipeline([
            ["new york", "nyc", "boston"],
            ["london", "london uk", "paris"],
        ])
        np.testing.assert_array_equal(reliabilities, [1, 1, 0])
        np.testing.assert_allclose(weights, [2, 2, -1], atol=1e-8, rtol=0)

    def test_pipeline_exact_answers_unchanged(self):
        _, reliabilities = _run_pipeline([
            ["rome", "rome", "milan"],
            ["seoul", "seoul", "busan"],
        ])
        np.testing.assert_array_equal(reliabilities, [1, 1, 0])

    def test_pipeline_abstaining_source_is_not_estimated(self):
        with self.assertRaisesRegex(ValueError, r"source.*\[1\]"):
            _run_pipeline([["paris", IDK], ["seoul", IDK]])

    def test_no_evidence_for_any_source_is_explicit_error(self):
        with self.assertRaisesRegex(ValueError, r"source.*\[0, 1\]"):
            RELIABILITY.update_reliability([[IDK, IDK]], [IDK])

    def test_empty_cohort_is_explicit_error(self):
        with self.assertRaisesRegex(ValueError, "no candidate"):
            RELIABILITY.update_reliability([], [])

    def test_stable_initialization_falls_back_if_subset_has_no_evidence(self):
        # First row has consensus but source 2 abstains. All three have
        # evidence on the full cohort. The second row is not a majority.
        rows = [["rome", "rome", IDK], ["paris", "london", "seoul"]]
        for iterations in (1, 8):
            with self.subTest(iterations=iterations):
                with contextlib.redirect_stdout(io.StringIO()), np.errstate(
                    invalid="raise", divide="raise"
                ):
                    w, rel = RELIABILITY.iterative_weighted_majority_voting(
                        rows, 3, iterations, 1e-12
                    )
                np.testing.assert_array_equal(rel, [1, 0.5, 0])
                np.testing.assert_array_equal(w, [2, 0.5, -1])

    def test_normal_abstentions_preserve_conditional_denominator(self):
        rows = [["a", "a", "b"], ["c", IDK, "d"]]
        for candidates in (rows, np.array(rows)):
            with self.subTest(candidate_type=type(candidates).__name__):
                actual = RELIABILITY.update_reliability(candidates, ["a", "c"])
                np.testing.assert_array_equal(actual, [1, 1, 0])

    def test_seeded_complete_observations_exact_oracle(self):
        # Eight rows make all denominators powers of two, preserving exact
        # arithmetic even under deterministic ties.
        rng = random.Random(8473)
        with contextlib.redirect_stdout(io.StringIO()):
            for case in range(128):
                rows = [[rng.choice("abc") for _ in range(4)] for _ in range(8)]
                actual = RELIABILITY.iterative_weighted_majority_voting(
                    rows, 4, 8, 0, stable_initialization=False
                )
                expected = _no_abstention_oracle(rows, 4, 8)
                for got, want in zip(actual, expected):
                    with self.subTest(case=case):
                        np.testing.assert_array_equal(got, want)


if __name__ == "__main__":
    unittest.main()
