# Release notes

## 1.1.0 (unreleased)

First release since 1.0 (August 2024). It brings support for current Python, NumPy 2
and ONNX Runtime versions, fixes several quantization options that were accepted but
ignored, and moves releases to tested, manually approved publication. Python 3.10 is no
longer supported.

### Compatibility changes

- Supported Python versions are now **3.11 through 3.14**. Python 3.10 support is
  dropped. Package metadata requires `>=3.11`; later Python versions need
  validation before they are advertised as supported.
- Runtime dependencies now have explicit minimum versions, tested together in CI.
  Current compatible dependencies are tested separately. See the
  [compatibility policy](Compatibility.md) for the version table and platform matrix.
- Python-specific minimums provide binary wheels on the supported interpreters.
  NumPy 1.26.4 remains supported on Python 3.11/3.12; Python 3.13/3.14 require
  NumPy >=2.3.5. Current compatible NumPy 2 versions are also tested.
  Transformers remains below version 5.
- `packaging` is now an explicit dependency because the library imports it directly.
- Python 3.11-3.13 run the full suite with Optimum `<2` and PyTorch `<2.9`.
  Python 3.14 runs the portable suite and installed quantization checks while
  released Optimum exporters lack Python 3.14 support. Exporter constraints may
  select an older Transformers version than a runtime-only install.

### New features

- Weight-only quantization (RTN, GPTQ, AWQ) can produce the QDQ format with
  `quant_format=QuantFormat.QDQ`. This requires ONNX Runtime >= 1.19, a model opset
  >= 21, and 4- or 8-bit weights; otherwise the QOperator format is used.
  See [#35](https://github.com/onnx/neural-compressor/pull/35) and
  [#78](https://github.com/onnx/neural-compressor/pull/78).
- New Stable Diffusion v1.5 example. See [#34](https://github.com/onnx/neural-compressor/pull/34).

### Quantization fixes

- SmoothQuant settings supplied through the ONNX Runtime-style
  `StaticQuantConfig.extra_options` API now reach the smoothing transform. Alpha,
  folding, operation types, calibration iterations, per-operation scales, and
  auto-alpha settings previously fell back silently to transform defaults. Native
  `SmoothQuantConfig` parameters remain supported.
- SmoothQuant calibration now runs on the configured execution provider.
  Previously it always used `CPUExecutionProvider`, whatever provider was requested.
- SmoothQuant auto-alpha tuning now scores every candidate alpha on the same first
  `calib_iter` calibration samples. Previously calibration had already consumed the
  data reader, so candidates were scored on leftover samples or on none, and the
  first candidate was usually selected. Auto-alpha results can change.
- The SmoothQuant auto-alpha search space now includes both `alpha_min` and
  `alpha_max` and never leaves that range. Previously, floating-point steps could
  drop `alpha_max` (as with the default 0.3–0.7 range) or produce a value slightly
  above it. Invalid ranges (outside [0, 1], `alpha_min > alpha_max`, or a
  non-positive `alpha_step`) now raise `ValueError`.
- Static and dynamic quantization now honor `reduce_range=True`, including
  per-channel weights. Previously the option was accepted but not forwarded to
  the quantizers. Explicit reduced-range requests now generate 7-bit weights,
  which can change quantized model contents and inference results. The default
  remains `reduce_range=False`. Revalidate accuracy when regenerating models that
  explicitly request reduced range. See [#56](https://github.com/onnx/neural-compressor/pull/56).
- 8-bit weight-only quantization with `quant_format=QuantFormat.QDQ` now stores integer
  weights. Previously all non-4-bit weights stayed float32 (simulated quantization), so
  the model did not get smaller. That fallback, still used for 8-bit QOperator, now logs
  a warning. See [#78](https://github.com/onnx/neural-compressor/pull/78).
- 4-bit weight-only quantization in the QOperator format now always packs unsigned
  weights, as `MatMulNBits` expects. Previously `weight_dtype="int"`, the default of
  `RTNConfig`, `GPTQConfig` and `AWQConfig`, packed signed values and the model silently
  returned wrong results. Regenerate models that were quantized this way.
  See [#88](https://github.com/onnx/neural-compressor/pull/88).
- `quantize()` keeps single-file models as single files instead of always writing an
  `.onnx_data` file, accepts an in-memory `onnx.ModelProto` as declared, and runs its
  graph optimization explicitly on `CPUExecutionProvider`.
  See [#79](https://github.com/onnx/neural-compressor/pull/79).
- Weight-only quantization (RTN, GPTQ, AWQ) now quantizes a `MatMul` followed by a
  bias `Add` when the input is 2-D. The graph optimization before quantization fused
  them into a `Gemm`, which is not quantized, so those weights silently stayed float32.
  AWQ auto-scaling now skips a `MatMul` that reads a graph input. It scaled the weight,
  but with no node before the `MatMul` to absorb the inverse scale, the output changed.
  See [#82](https://github.com/onnx/neural-compressor/pull/82).

### Other fixes

- Importing `onnx_neural_compressor.quantization` no longer fails on current Windows,
  which no longer ships `wmic`. See [#52](https://github.com/onnx/neural-compressor/pull/52).
- Automatic execution-provider detection now returns `DmlExecutionProvider` for DirectML
  instead of `DnnlExecutionProvider`. See [#40](https://github.com/onnx/neural-compressor/pull/40).

### Packaging and releases

- A single `VERSION_NUMBER` controls builds, installed package versions, and
  quantized-model producer versions. The old version-module import remains supported.
- Release CI validates wheels and source archives before manual publication through
  PyPI Trusted Publishing. See [the release process](Releasing.md).

### Project infrastructure

- CI runs on GitHub Actions, replacing Azure Pipelines, including model smoke tests and
  coverage ([#54](https://github.com/onnx/neural-compressor/pull/54)).
- Ruff replaces the previous linters and now rejects unused imports
  ([#59](https://github.com/onnx/neural-compressor/pull/59),
  [#74](https://github.com/onnx/neural-compressor/pull/74)). CodeQL, zizmor and Dependabot
  check the code and workflows.

### Known issues

These limitations are tracked in [#69](https://github.com/onnx/neural-compressor/issues/69):

- SmoothQuant requires all calibration samples to have the same shape; variable-length
  inputs are not supported.
- SmoothQuant auto-alpha tuning creates a new inference session for every candidate alpha and layer,
  which is slow and memory-intensive on large models.
- Static quantization with entropy or percentile calibration keeps the activations of every calibration sample in
  memory until all samples are read, so peak memory grows with the calibration set size.

Full list of changes: [v1.0...main](https://github.com/onnx/neural-compressor/compare/v1.0...main).
