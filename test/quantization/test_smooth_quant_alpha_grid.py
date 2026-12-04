# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""The SmoothQuant auto-alpha search space includes alpha_max and stays in range."""

import numpy as np
import onnx
import pytest

from onnx_neural_compressor import data_reader
from onnx_neural_compressor.algorithms.smoother import core


@pytest.mark.parametrize(
    ("alpha_min", "alpha_max", "alpha_step", "expected"),
    [
        # Default configuration: np.arange dropped alpha_max = 0.7.
        (0.3, 0.7, 0.05, [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]),
        # np.arange ended at 0.40000000000000013, above alpha_max.
        (0.1, 0.4, 0.05, [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]),
        (0.3, 0.5, 0.1, [0.3, 0.4, 0.5]),
        # The step does not land on alpha_max: append it, never step past it.
        (0.1, 0.9, 0.3, [0.1, 0.4, 0.7, 0.9]),
        # A step larger than the range still evaluates both ends.
        (0.4, 0.6, 0.5, [0.4, 0.6]),
        (0.5, 0.5, 0.05, [0.5]),
        (0.0, 1.0, 0.25, [0.0, 0.25, 0.5, 0.75, 1.0]),
    ],
)
def test_alpha_search_space(alpha_min, alpha_max, alpha_step, expected):
    alphas = core._alpha_search_space(alpha_min, alpha_max, alpha_step)

    assert alphas == pytest.approx(expected, abs=1e-12)
    # Exact comparison: a candidate even 1e-16 past either bound is out of range.
    assert all(alpha_min <= alpha <= alpha_max for alpha in alphas)


@pytest.mark.parametrize(
    ("alpha_min", "alpha_max"),
    [
        (0.1 + 0.2, 0.7),
        (0.3, 0.7000000005),
    ],
)
def test_alpha_search_space_preserves_exact_non_rounded_bounds(alpha_min, alpha_max):
    alphas = core._alpha_search_space(alpha_min, alpha_max, 0.05)

    assert alphas[0] == alpha_min
    assert alphas[-1] == alpha_max
    assert all(alpha_min <= alpha <= alpha_max for alpha in alphas)


@pytest.mark.parametrize(
    ("alpha_min", "alpha_max", "alpha_step"),
    [
        (0.7, 0.3, 0.05),  # empty range
        (-0.1, 0.5, 0.1),  # below 0
        (0.5, 1.1, 0.1),  # above 1
        (0.3, 0.7, 0.0),  # would never advance
        (0.3, 0.7, -0.05),
    ],
)
def test_alpha_search_space_rejects_invalid_arguments(alpha_min, alpha_max, alpha_step):
    with pytest.raises(ValueError):
        core._alpha_search_space(alpha_min, alpha_max, alpha_step)


def _matmul_model():
    weight = onnx.numpy_helper.from_array(np.random.default_rng(0).standard_normal((4, 3)).astype(np.float32), "W")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["X", "W"], ["Y"], name="matmul")],
        "matmul",
        [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [2, 4])],
        [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [2, 3])],
        [weight],
    )
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])


class _Reader(data_reader.CalibrationDataReader):
    def __init__(self, count=3):
        rng = np.random.default_rng(1)
        self._data = [{"X": rng.standard_normal((2, 4)).astype(np.float32)} for _ in range(count)]
        self.rewind()

    def get_next(self):
        return next(self._iter, None)

    def rewind(self):
        self._iter = iter(self._data)


def test_auto_alpha_evaluates_alpha_max(monkeypatch):
    evaluated = []
    real_get_smooth_scales = core.Smoother._get_smooth_scales

    def get_smooth_scales(self, alpha, target_list=[]):
        if target_list:  # only the per-candidate calls during auto-alpha tuning
            evaluated.append(alpha)
        return real_get_smooth_scales(self, alpha, target_list)

    monkeypatch.setattr(core.Smoother, "_get_smooth_scales", get_smooth_scales)

    smoother = core.Smoother(_matmul_model(), _Reader())
    smoother.transform(
        alpha="auto",
        calib_iter=2,
        auto_alpha_args={"alpha_min": 0.3, "alpha_max": 0.7, "alpha_step": 0.05, "attn_method": "min"},
    )

    assert evaluated == pytest.approx([0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7], abs=1e-12)
    assert all(0.3 <= alpha <= 0.7 for alpha in evaluated)
