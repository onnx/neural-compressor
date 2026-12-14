import numpy as np
import onnx
import pytest

from onnx_neural_compressor.algorithms import utility as quant_utils


class TestQuantUtility:
    def test_pad_tensor(self):
        data = np.random.random((100, 32))
        group_size = 32
        k_blocks = (100 - 1) // 32 + 1
        pad_data = quant_utils.pad_tensor(data, group_size, k_blocks)
        assert pad_data.shape == (k_blocks * group_size, 32)

    @pytest.mark.parametrize(
        "qtype, values",
        [
            (onnx.TensorProto.UINT8, [-1, 0, 254]),
            (onnx.TensorProto.INT8, [-254, 0, 1]),
        ],
    )
    def test_qdq_data_subtracts_zero_point_without_wraparound(self, qtype, values):
        # Each range spans exactly 255 steps, so the scale is one.
        data = np.array(values, dtype=np.float32)
        result = quant_utils.qdq_data(data, qtype, sym=False)

        np.testing.assert_array_equal(result, data)

    def test_qdq_data_broadcasts_unsigned_group_zero_points(self):
        data = np.array([[-1, 0, 14], [-28, 0, 2]], dtype=np.float32)
        result = quant_utils.qdq_data(data, "uint4", sym=False, axis=1)

        np.testing.assert_array_equal(result, data)

    def test_quant_dequant_data(self):
        data = np.random.random((100, 32))
        qrange = quant_utils.get_qmin_qmax_for_qType(
            qType=onnx.TensorProto.UINT8,
            reduce_range=False,
            sym=True,
        )
        assert qrange[0] == 0
        assert qrange[1] == 255

        rmin = np.min(np.min(data), 0)
        rmax = np.max(np.max(data), 0)

        _, _, zero_point, scale, quantized_data = quant_utils.quantize_data(
            data=data,
            qType=onnx.TensorProto.UINT8,
            sym=True,
        )

        dq_data = quant_utils.dequantize_data(
            tensor_value=quantized_data,
            scale_value=scale,
            zo_value=zero_point,
        )
        assert np.max(np.abs(dq_data - data)) < 0.005

        _, _, zero_point, scale, quantized_data = quant_utils.quantize_data_per_channel(
            data=data,
            qType=onnx.TensorProto.UINT8,
            sym=True,
            axis=1,
        )

        dq_data = quant_utils.dequantize_data(
            tensor_value=quantized_data,
            scale_value=scale,
            zo_value=zero_point,
            axis=1,
        )

        assert np.max(np.abs(dq_data - data)) < 0.005
