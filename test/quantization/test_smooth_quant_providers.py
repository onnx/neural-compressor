# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""SmoothQuant calibration must use the requested execution provider."""

import numpy as np
import onnx
import onnxruntime
import pytest

from onnx_neural_compressor import data_reader
from onnx_neural_compressor.algorithms.smoother import calibrator, core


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


def test_calibration_session_uses_requested_execution_provider(monkeypatch):
    requested = "CUDAExecutionProvider"
    used = []
    real_session = onnxruntime.InferenceSession

    def recording_session(model, sess_options=None, providers=None, **kwargs):
        used.append(list(providers))
        return real_session(model, sess_options, providers=["CPUExecutionProvider"], **kwargs)

    monkeypatch.setattr(calibrator.onnxruntime, "InferenceSession", recording_session)

    smoother = core.Smoother(_matmul_model(), _Reader(), execution_provider=requested)
    smoother.transform(alpha=0.5, calib_iter=2)

    assert used == [[requested]]


def test_calibrator_rejects_unknown_arguments():
    # The misspelling that hid the provider; passed dynamically because it is invalid on purpose.
    misspelled = {"execution_provider": ["CPUExecutionProvider"]}
    with pytest.raises(TypeError):
        calibrator.Calibrator(None, None, **misspelled)
