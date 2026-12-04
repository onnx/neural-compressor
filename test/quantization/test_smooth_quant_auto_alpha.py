# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Every SmoothQuant auto-alpha candidate must be scored on calibration data."""

import numpy as np
import onnx

from onnx_neural_compressor import data_reader
from onnx_neural_compressor.algorithms.smoother import core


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
    def __init__(self, count):
        rng = np.random.default_rng(1)
        self._data = [{"X": rng.standard_normal((2, 4)).astype(np.float32)} for _ in range(count)]
        self.served = []
        self.rewind()

    def get_next(self):
        if self._next >= len(self._data):
            return None
        self.served.append(self._next)
        self._next += 1
        return self._data[self._next - 1]

    def rewind(self):
        self._next = 0


def test_each_auto_alpha_candidate_sees_the_same_calib_iter_samples(monkeypatch):
    calib_iter = 2
    reader = _Reader(count=5)
    served_per_candidate = []
    real_get_output_loss = core.Smoother._get_output_loss

    def get_output_loss(self, *args, **kwargs):
        start = len(reader.served)
        loss = real_get_output_loss(self, *args, **kwargs)
        served_per_candidate.append(reader.served[start:])
        return loss

    monkeypatch.setattr(core.Smoother, "_get_output_loss", get_output_loss)

    # More samples than calib_iter, so both the rewind and the iteration limit matter.
    smoother = core.Smoother(_matmul_model(), reader)
    smoother.transform(
        alpha="auto",
        calib_iter=calib_iter,
        auto_alpha_args={"alpha_min": 0.2, "alpha_max": 0.6, "alpha_step": 0.2, "attn_method": "min"},
    )

    assert len(served_per_candidate) >= 2
    assert served_per_candidate == [[0, 1]] * len(served_per_candidate)
