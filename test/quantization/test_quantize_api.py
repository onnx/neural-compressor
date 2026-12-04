# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Model handling of the ORT-like quantize() entry point."""

import numpy as np
import onnx
import onnxruntime as ort

from onnx_neural_compressor.quantization import QuantType, config, quantize


def _matmul_model(k=64, n=64):
    weight = np.random.default_rng(0).standard_normal((k, n)).astype(np.float32)
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["X", "W"], ["Y"], name="matmul")],
        "matmul",
        [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, k])],
        [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, n])],
        [onnx.numpy_helper.from_array(weight, "W")],
    )
    return onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)])


def _dynamic_config():
    return config.DynamicQuantConfig(weight_type=QuantType.QInt8)


def _uses_external_data(path):
    model = onnx.load(path, load_external_data=False)
    return any(onnx.external_data_helper.uses_external_data(init) for init in model.graph.initializer)


def _runs(path):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"X": np.ones((1, 64), dtype=np.float32)})[0].shape == (1, 64)


def test_single_file_model_stays_single_file(tmp_path):
    source = tmp_path / "model.onnx"
    onnx.save(_matmul_model(), source)
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    quantize(str(source), str(output_dir / "model_q.onnx"), _dynamic_config())

    assert [path.name for path in output_dir.iterdir()] == ["model_q.onnx"]
    assert not _uses_external_data(output_dir / "model_q.onnx")
    assert _runs(output_dir / "model_q.onnx")


def test_external_data_model_keeps_external_data(tmp_path):
    source = tmp_path / "model.onnx"
    onnx.save(_matmul_model(), source, save_as_external_data=True, location="model.onnx_data", size_threshold=0)

    quantize(str(source), str(tmp_path / "model_q.onnx"), _dynamic_config())

    assert _uses_external_data(tmp_path / "model_q.onnx")
    assert _runs(tmp_path / "model_q.onnx")


def test_model_proto_input(tmp_path):
    quantize(_matmul_model(), str(tmp_path / "model_q.onnx"), _dynamic_config())

    assert _runs(tmp_path / "model_q.onnx")


def test_optimization_session_uses_cpu_provider(tmp_path, monkeypatch):
    source = tmp_path / "model.onnx"
    onnx.save(_matmul_model(), source)
    calls = []
    real_session = ort.InferenceSession

    def recording_session(model, sess_options=None, providers=None, **kwargs):
        calls.append((providers, sorted(kwargs)))
        return real_session(model, sess_options, providers=["CPUExecutionProvider"], **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", recording_session)

    quantize(str(source), str(tmp_path / "model_q.onnx"), _dynamic_config())

    assert calls[0] == (["CPUExecutionProvider"], [])
