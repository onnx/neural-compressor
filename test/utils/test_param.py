"""Tests for tuning param components."""

from typing import List

from onnx_neural_compressor.quantization import config


class TestTuningParam:
    def test_is_tunable_same_type(self):
        # Test when tunable_type has the same type as the default value
        param = config.TuningParam("param_name", [1, 2, 3], List[int])
        assert param.is_tunable([4, 5, 6])
        assert not param.is_tunable(["not_an_int"])

    def test_is_tunable_recursive(self):
        # Test recursive type checking for iterables
        param = config.TuningParam("param_name", [[1, 2], [3, 4]], List[List[int]])
        assert param.is_tunable([[5, 6], [7, 8]])
        # TODO: double check if this is the expected behavior
        assert param.is_tunable([[5, 6], [7, "8"]])
        assert str(param) == "TuningParam(name=param_name, tunable_type=typing.List[typing.List[int]], options=None)."
