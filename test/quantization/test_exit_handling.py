"""Tests for reliable process-exit handling in quantization entry points."""

import unittest
from unittest import mock

import onnxruntime as ort

from onnx_neural_compressor.quantization import algorithm_entry, tuning


class _EmptyQuantConfig:
    op_types_to_quantize = []


class TestAlgorithmEntryExitHandling(unittest.TestCase):
    def test_static_quantization_without_candidate_ops_uses_sys_exit(self):
        with mock.patch.object(algorithm_entry.sys, "exit", side_effect=SystemExit) as mock_exit:
            with self.assertRaises(SystemExit):
                algorithm_entry.static_quantize_entry("unused.onnx", _EmptyQuantConfig(), None)

        mock_exit.assert_called_once_with(0)

    def test_dynamic_quantization_without_candidate_ops_uses_sys_exit(self):
        with mock.patch.object(algorithm_entry.sys, "exit", side_effect=SystemExit) as mock_exit:
            with self.assertRaises(SystemExit):
                algorithm_entry.dynamic_quantize_entry("unused.onnx", _EmptyQuantConfig())

        mock_exit.assert_called_once_with(0)


class TestAutotuneExitHandling(unittest.TestCase):
    def test_evaluation_failure_uses_sys_exit(self):
        def eval_fn(_model):
            raise RuntimeError("evaluation failed")

        tuning_components = ([], mock.Mock(), mock.Mock())
        with (
            mock.patch.object(tuning, "init_tuning", return_value=tuning_components),
            mock.patch.object(tuning.sys, "exit", side_effect=SystemExit) as mock_exit,
        ):
            with self.assertRaises(SystemExit):
                tuning.autotune(
                    "unused.onnx",
                    object(),
                    eval_fn,
                    optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                )

        mock_exit.assert_called_once_with(0)

    def test_no_acceptable_quantized_model_uses_sys_exit(self):
        tuning_components = ([], mock.Mock(), mock.Mock())
        with (
            mock.patch.object(tuning, "init_tuning", return_value=tuning_components),
            mock.patch.object(tuning.sys, "exit", side_effect=SystemExit) as mock_exit,
        ):
            with self.assertRaises(SystemExit):
                tuning.autotune(
                    "unused.onnx",
                    object(),
                    lambda _model: 1.0,
                    optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
                )

        mock_exit.assert_called_once_with(0)


if __name__ == "__main__":
    unittest.main()
