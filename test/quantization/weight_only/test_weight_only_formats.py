# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Weight-only quantization stores weights in the requested format."""

import logging

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from packaging import version

from onnx_neural_compressor import data_reader
from onnx_neural_compressor.quantization import QuantFormat, algorithm_entry, config, matmul_nbits_quantizer


def _matmul_model(path, k=256, n=64, bias=False):
    weight = np.random.default_rng(0).standard_normal((k, n)).astype(np.float32)
    nodes = [onnx.helper.make_node("MatMul", ["X", "W"], ["Y"], name="matmul")]
    initializers = [onnx.numpy_helper.from_array(weight, "W")]
    if bias:
        nodes[0].output[0] = "matmul_out"
        nodes.append(onnx.helper.make_node("Add", ["matmul_out", "B"], ["Y"], name="add"))
        initializers.append(onnx.numpy_helper.from_array(np.ones(n, dtype=np.float32), "B"))
    graph = onnx.helper.make_graph(
        nodes,
        "matmul",
        [onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, [1, k])],
        [onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, [1, n])],
        initializers,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 21)])
    model.ir_version = 10
    onnx.save(model, path)
    return path


def _quantize(path, bits, quant_format):
    quantizer = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        str(path),
        n_bits=bits,
        block_size=32,
        is_symmetric=True,
        algo_config=matmul_nbits_quantizer.RTNWeightOnlyQuantConfig(quant_format=quant_format),
    )
    quantizer.process()
    return quantizer.model


def _initializers(model):
    return {init.name: init for init in model.graph.initializer}


def _float_elements(model):
    return sum(int(np.prod(init.dims)) for init in model.graph.initializer if init.data_type == onnx.TensorProto.FLOAT)


requires_qdq = pytest.mark.skipif(
    version.Version(ort.__version__) < version.Version("1.19.0"), reason="blocked QDQ needs onnxruntime >= 1.19"
)


@requires_qdq
@pytest.mark.parametrize(("bits", "weight_types"), [(4, {"INT4", "UINT4"}), (8, {"INT8", "UINT8"})])
def test_qdq_format_stores_integer_weights(tmp_path, bits, weight_types):
    path = _matmul_model(tmp_path / "model.onnx")
    model = _quantize(path, bits, QuantFormat.QDQ)

    assert [node.op_type for node in model.graph.node] == ["DequantizeLinear", "MatMul"]
    q_weight = _initializers(model)[model.graph.node[0].input[0]]
    assert onnx.TensorProto.DataType.Name(q_weight.data_type) in weight_types
    # Only the per-block scales stay float: 256 x 64 weights in blocks of 32.
    assert _float_elements(model) == 256 * 64 // 32

    x = np.random.default_rng(1).standard_normal((1, 256)).astype(np.float32)
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
    actual = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
    relative_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative_error < (0.25 if bits == 4 else 0.02)


def test_qoperator_4bit_uses_matmulnbits(tmp_path):
    model = _quantize(_matmul_model(tmp_path / "model.onnx"), 4, QuantFormat.QOperator)

    assert [node.op_type for node in model.graph.node] == ["MatMulNBits"]


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("weight_dtype", ["int", "uint"])
@pytest.mark.parametrize("quant_format", [QuantFormat.QOperator, pytest.param(QuantFormat.QDQ, marks=requires_qdq)])
def test_4bit_output_does_not_depend_on_weight_dtype(tmp_path, quant_format, weight_dtype, symmetric):
    path = _matmul_model(tmp_path / "model.onnx")
    quant_config = config.RTNConfig(weight_dtype=weight_dtype, weight_sym=symmetric, quant_format=quant_format)
    model = algorithm_entry.rtn_quantize_entry(str(path), quant_config)

    x = np.random.default_rng(1).standard_normal((1, 256)).astype(np.float32)
    expected = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
    actual = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"X": x})[0]
    # MatMulNBits reads its weights as unsigned, so signed ones gave an error above 2
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.25


def test_simulated_8bit_quantization_warns(tmp_path, caplog):
    path = _matmul_model(tmp_path / "model.onnx")
    with caplog.at_level(logging.WARNING):
        model = _quantize(path, 8, QuantFormat.QOperator)

    assert [node.op_type for node in model.graph.node] == ["MatMul"]
    assert _float_elements(model) == 256 * 64
    assert "simulated quantization" in caplog.text


def test_qoperator_4bit_quantizes_matmul_with_bias(tmp_path):
    # ORT's basic graph optimization would fuse this 2-D MatMul + Add into a Gemm, which is not quantized
    model = _quantize(_matmul_model(tmp_path / "model.onnx", bias=True), 4, QuantFormat.QOperator)

    assert [node.op_type for node in model.graph.node] == ["MatMulNBits", "Add"]


class _RowReader(data_reader.CalibrationDataReader):
    def __init__(self, rows):
        self.rows = rows
        self.rewind()

    def get_next(self):
        return next(self.iter_next, None)

    def rewind(self):
        self.iter_next = iter({"X": row[None]} for row in self.rows)


@pytest.mark.parametrize("bias", [False, True])
def test_awq_keeps_output_of_matmul_on_graph_input(tmp_path, bias):
    # No node produces X, so AWQ cannot fold 1 / scale into one and must leave the weight unscaled
    path = _matmul_model(tmp_path / "model.onnx", k=64, n=64, bias=bias)
    # Input channels with very different magnitudes make AWQ choose strongly non-uniform scales
    x = (np.random.default_rng(1).standard_normal((8, 64)) * np.geomspace(1e-3, 100, 64)).astype(np.float32)
    quantizer = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        str(path),
        n_bits=4,
        block_size=32,
        is_symmetric=True,
        algo_config=matmul_nbits_quantizer.AWQWeightOnlyQuantConfig(calibration_data_reader=_RowReader(x)),
    )
    quantizer.process()

    float_session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    quant_session = ort.InferenceSession(quantizer.model.SerializeToString(), providers=["CPUExecutionProvider"])
    expected = np.concatenate([float_session.run(None, {"X": row[None]})[0] for row in x])
    actual = np.concatenate([quant_session.run(None, {"X": row[None]})[0] for row in x])
    # 0.1 with the weight left unscaled, 0.3 with it scaled and the input not
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 0.15
