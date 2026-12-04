# Copyright (c) 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pathlib
import tempfile
from typing import Union

import onnx
import onnxruntime as ort
from google.protobuf.message import EncodeError

from onnx_neural_compressor import constants
from onnx_neural_compressor.quantization import algorithm_entry as algos
from onnx_neural_compressor.quantization import config


def _needs_external_data(model: onnx.ModelProto) -> bool:
    """Return whether the model already uses external data or is too large for one protobuf file."""
    if any(onnx.external_data_helper.uses_external_data(init) for init in model.graph.initializer):
        return True
    try:
        return model.ByteSize() > constants.MAXIMUM_PROTOBUF
    except EncodeError:
        return True


# ORT-like user-facing API
def quantize(
    model_input: Union[str, pathlib.Path, onnx.ModelProto],
    model_output: Union[str, pathlib.Path],
    quant_config: config.BaseConfig,
    optimization_level: ort.GraphOptimizationLevel = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
):
    with tempfile.TemporaryDirectory(prefix="ort.opt.") as tmp_dir:
        if isinstance(model_input, onnx.ModelProto):
            # The quantization entries and ONNX Runtime read the model from a file.
            external_data = _needs_external_data(model_input)
            input_path = pathlib.Path(tmp_dir).joinpath("input.onnx").as_posix()
            onnx.save_model(
                model_input,
                input_path,
                save_as_external_data=external_data,
                all_tensors_to_one_file=True,
                location="input.onnx_data",
            )
            model_input = input_path
        else:
            external_data = _needs_external_data(onnx.load(model_input, load_external_data=False))

        if optimization_level != ort.GraphOptimizationLevel.ORT_DISABLE_ALL:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = optimization_level
            sess_options.optimized_model_filepath = pathlib.Path(tmp_dir).joinpath("opt.onnx").as_posix()
            # Keep the input's storage format: a single-file model stays a single file.
            if external_data:
                sess_options.add_session_config_entry(
                    "session.optimized_model_external_initializers_file_name", "opt.onnx_data"
                )
                sess_options.add_session_config_entry(
                    "session.optimized_model_external_initializers_min_size_in_bytes", "1024"
                )
            session = ort.InferenceSession(str(model_input), sess_options, providers=["CPUExecutionProvider"])
            del session
            model_input = sess_options.optimized_model_filepath

        if isinstance(quant_config, config.StaticQuantConfig):
            if quant_config.extra_options.get("SmoothQuant", False):
                algos.smooth_quant_entry(
                    model_input, quant_config, quant_config.calibration_data_reader, model_output=model_output
                )
            else:
                algos.static_quantize_entry(
                    model_input, quant_config, quant_config.calibration_data_reader, model_output=model_output
                )
        elif isinstance(quant_config, config.DynamicQuantConfig):
            algos.dynamic_quantize_entry(model_input, quant_config, model_output=model_output)
        else:
            raise TypeError(
                "Invalid quantization config type, it must be either StaticQuantConfig or DynamicQuantConfig."
            )
