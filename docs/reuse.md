# REUSE licensing metadata

The repository is adopting the [REUSE Specification](https://reuse.software/)
to make file-level licensing and copyright information machine-readable.
The project license remains [Apache-2.0](../LICENSE); existing notices and
third-party licensing terms must be preserved.

To inspect the current status locally, install the same tool version used by CI
and run the audit from the repository root:

```bash
python -m pip install reuse==6.3.0
reuse lint
```

The initial audit is informational: most files still lack REUSE-readable
copyright information, and the origins and terms of some files need review.
The CI job reports a warning when the audit does not pass; a green job does not
mean the repository is REUSE-compliant. Do not assign copyright holders or
license terms to files without evidence, and retain existing file headers and
notices when adding metadata.

For files that cannot carry headers, use a `.license` sidecar or an explicit
annotation in [REUSE.toml](../REUSE.toml), following the REUSE documentation.
Add the corresponding license text under `LICENSES/` for every SPDX license
used. Review file provenance and resolve the remaining audit findings before
making `reuse lint` a required CI check.

## Known items to review

- Six files carry both an MIT notice (Copyright 2023 MIT HAN Lab) and an Intel
  Apache-2.0 notice: `onnx_neural_compressor/algorithms/layer_wise/core.py`,
  `onnx_neural_compressor/algorithms/utility.py`,
  `onnx_neural_compressor/algorithms/weight_only/awq.py`,
  `onnx_neural_compressor/algorithms/weight_only/gptq.py`,
  `onnx_neural_compressor/algorithms/weight_only/rtn.py` and
  `onnx_neural_compressor/quantization/quant_utils.py`. They need
  `Apache-2.0 AND MIT` and `LICENSES/MIT.txt`.
- [LICENSE](../LICENSE) appends a notice for Intel Corporation and YANDEX LLC
  and refers to a `THIRD-PARTY-PROGRAMS` file that is not in the repository.
  Find out which files the YANDEX notice covers and whether the reference is
  still needed.
- Most Python files carry an Intel Corporation Apache-2.0 header in prose
  form; REUSE can only read them once they also have `SPDX-FileCopyrightText`
  and `SPDX-License-Identifier` lines.
- Images under `docs/imgs/` and the example images under `examples/` need an
  annotation in `REUSE.toml` once their origin is known.
