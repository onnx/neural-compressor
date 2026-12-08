# Releasing ONNX Neural Compressor

Releases use one `VERSION_NUMBER` file, version tags on `main`, `X.Y.ZrcN`
candidates, manual publication, protected environments, and PyPI Trusted Publishing. The package is
pure Python, so a single universal wheel and source archive serve all platforms.

## Version source

`VERSION_NUMBER` is the only maintained package version. Setuptools reads it
declaratively from `pyproject.toml` without Git or importing the package, and
`MANIFEST.in` includes it in the source archive. Builds from a checkout and from
an extracted source archive therefore use the same version. Installed callers
can use `onnx_neural_compressor.__version__`;
the existing `onnx_neural_compressor.version.__version__` import remains supported.
Both read installed distribution metadata. Uninstalled source reports `unknown`.

The initial `1.0.0` is equivalent to the previously published `1.0`; this setup
change does not select a new release or make that version publishable again.

## One-time administrator setup

Create GitHub environments `testpypi` and `pypi`, with required release reviewers
and deployment tag restrictions allowing `v*`. Protect `main` and version tags;
these settings are not created by the YAML. Existing environments restricted to
`rel-*` branches must be updated to allow version tags before publishing.

Register a Trusted Publisher on the `onnx-neural-compressor` project on both
TestPyPI and PyPI with:

| Field | Value |
| --- | --- |
| Owner | `onnx` |
| Repository | `neural-compressor` |
| Workflow filename | `release.yml` |
| Environment | `testpypi` or `pypi`, respectively |

See [PyPI's Trusted Publishing instructions](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
No PyPI token or password is stored in GitHub. These settings need administrator
access and must be configured before requesting publication.

## Prepare a release

1. Agree on `X.Y.Z` and prepare notes covering changes, compatibility changes,
   Python/dependency support, and known issues. Link the relevant PRs.
   Start from [the unreleased notes](ReleaseNotes.md) and verify the
   [compatibility policy](Compatibility.md) against the release's CI results.
2. Set `VERSION_NUMBER` to `X.Y.Zrc1` through a reviewed PR to `main`.
3. After CI passes, create the immutable `vX.Y.Zrc1` tag at that `main` commit.
4. Merge fixes to `main` and increment the candidate version before tagging a new
   candidate. Changes merged to `main` between candidates are included in the next one.

## Build and validate

The **Create Releases** workflow runs for PRs, pushes to `main`, merge
queues, weekly on Monday at 00:00 UTC, and manual dispatches. Automatic runs only
build preview artifacts, appending `.devYYYYMMDD` in UTC to `VERSION_NUMBER` in
the temporary checkout. They never publish and do not commit the version change.
Preview artifacts keep the `onnx-neural-compressor` distribution name; no separate
weekly PyPI project is needed.

For a release candidate or final build, select its version tag and choose:

- `build_mode: release` to build the exact checked-in version.
- `publish: none` for a dry run (the default publication choice).

The workflow builds the source archive and then builds its wheel from that archive,
checks metadata with Twine and verifies matching versions. It installs each artifact
into a separate clean environment on Linux, Windows, and macOS with Python 3.11
through 3.14 with both minimum and current compatible dependencies, runs `pip check`,
records resolved versions, and verifies version imports and dynamic/static
quantization round trips outside the checkout. Download both files from the
`distributions` artifact. Artifacts are retained for 30 days.

For a local exact-version build:

```shell
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

## Publish candidates and the final release

1. Run **Create Releases** from `vX.Y.Zrc1`, with `build_mode: release` and
   `publish: testpypi`. Review the successful checks and approve the environment
   deployment. The tag must match the version in `VERSION_NUMBER`.
2. Validate the candidate with downstream users. Candidates can also be published
   to PyPI by selecting `publish: pypi`, as in ONNX's release process.
3. Fix problems and increment the candidate number before publishing another build.
4. When ready, remove `rcN` in a reviewed PR on `main`. After CI passes, draft
   release notes and create the immutable `vX.Y.Z` tag at that commit.
5. Dispatch with `build_mode: release` and `publish: pypi`. After all artifact checks
   pass, approve the `pypi` deployment. The job attests and uploads the exact
   artifacts tested in that workflow run; it does not rebuild or check out code.
6. Publish the GitHub release notes and announce the release through the project's
   usual channels. Advance `main` to the next planned version in a reviewed PR.

Publication is accepted only for manual release builds in `onnx/neural-compressor`
at a matching version tag. Preview publication and mismatched versions fail
before the build. PyPI versions cannot be overwritten: use a new version for a
replacement. Never move a published release tag. Workflow dispatch itself does not
create tags, GitHub releases, environments, or publisher registrations.
