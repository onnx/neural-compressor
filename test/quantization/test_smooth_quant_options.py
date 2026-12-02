# Copyright (c) ONNX Neural Compressor Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Lightweight tests for SmoothQuant configuration forwarding."""

from onnx_neural_compressor.quantization import algorithm_entry, config


def test_static_config_forwards_smoothquant_extra_options():
    auto_alpha_args = {
        "alpha_min": 0.1,
        "alpha_max": 0.9,
        "alpha_step": 0.2,
        "attn_method": "mean",
    }
    quant_config = config.StaticQuantConfig(
        extra_options={
            "SmoothQuant": True,
            "SmoothQuantAlpha": "auto",
            "SmoothQuantFolding": False,
            "SmoothQuantOpTypes": ["MatMul"],
            "SmoothQuantCalibIter": 7,
            "SmoothQuantScalesPerOp": False,
            "AutoAlphaArgs": auto_alpha_args,
            "WeightSymmetric": False,
        }
    )

    assert algorithm_entry._smoothquant_transform_params(quant_config) == {
        "alpha": "auto",
        "folding": False,
        "op_types": ["MatMul"],
        "calib_iter": 7,
        "scales_per_op": False,
        "auto_alpha_args": auto_alpha_args,
    }


def test_native_smoothquant_config_parameters_are_preserved():
    auto_alpha_args = {
        "alpha_min": 0.2,
        "alpha_max": 0.8,
        "alpha_step": 0.1,
        "attn_method": "max",
    }
    quant_config = config.SmoothQuantConfig(
        alpha="auto",
        folding=False,
        op_types=["Gemm"],
        calib_iter=5,
        scales_per_op=False,
        auto_alpha_args=auto_alpha_args,
    )

    assert algorithm_entry._smoothquant_transform_params(quant_config) == {
        "alpha": "auto",
        "folding": False,
        "op_types": ["Gemm"],
        "auto_alpha_args": auto_alpha_args,
        "calib_iter": 5,
        "scales_per_op": False,
    }
