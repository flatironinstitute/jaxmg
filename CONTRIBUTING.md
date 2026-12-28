# Contributing

Please help us improve JAXMg. You can contribute by
[reporting a bug or suggesting a feature](https://github.com/flatironinstitute/jaxmg/issues),
improving the documentation, or
[opening a pull request](https://github.com/flatironinstitute/jaxmg/pulls)
with a code change. Contributions of any size are welcome.

For usage questions and support, use
[GitHub Discussions](https://github.com/flatironinstitute/jaxmg/discussions/categories/q-a).
Report reproducible bugs and feature requests through
[GitHub Issues](https://github.com/flatironinstitute/jaxmg/issues).

A typical contribution follows five steps:

1. pull a clean copy of the repository and create a branch;
2. set up a development environment;
3. make a focused change;
4. run the checks relevant to that change;
5. open a pull request describing the change and its validation.

## AI Agents
The use of an AI agent that autonomously writes code and submits pull requests or issues is not permitted in the JAXMg project. 
A human must check any generated contribution content according to the License and Responsibility sections above.

## Current development priority

1. We would like to make the JAXMg solver routines differentiable. This will
   require custom JVP and VJP rules that tell JAX how to propagate derivatives
   through the FFI-backed distributed calculations.

2. Provide users with a small tool to check their compute fabric and HPC setup.
   This will make it easier for users to debug and for us to provide support.

3. Investigate usage of cusolverMpMalloc or ncclMemAlloc for memory allocation.

## Pull a clean copy

Fork the repository first if you do not have write access. Then clone your fork
or the main repository, update `main`, and create a branch:

```bash
git clone https://github.com/flatironinstitute/jaxmg.git
cd jaxmg
git switch main
git pull --ff-only
git switch -c my-change
```

## Set up an environment

Create a virtual environment and install the development dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,checks]"
```

For documentation-only work on a system without CUDA, install `.[docs]` and
pytest instead.

## Make your changes

The main areas of the repository are:

- `src/jaxmg/` for the public Python interface and JAX integration;
- `src/cuda/` for memory redistribution and cuSOLVERMp routines;
- `tests/` for interface and distributed numerical tests;
- `docs/` for user guides, examples, and technical documentation;
- `.github/`, `.jenkins/`, and `pyproject.toml` for building and packaging.

Changes under `src/cuda/`, `CMakeLists.txt`, or `build_native_backend.sh` require a
native rebuild. Follow
[Building the native backend](https://flatironinstitute.github.io/jaxmg/latest/technical_details/building_from_source/)
before running the GPU tests.

Public behavior changes should include corresponding tests and documentation.

## Test your changes

Run the checks relevant to the change:

| Change | Check |
|---|---|
| Python API, validation, or layout metadata | `python -m pytest -q -m "not gpu" tests` |
| Documentation | `python -m mkdocs build --strict` |
| Native solver or redistribution code | Rebuild the backend and run the GPU tests |
| Packaging or dependencies | Build and install a wheel through the matching CUDA extra |

Python linting and type checking run on CPU without the native backend:

```bash
python -m pip install -e ".[checks]"
python -m ruff check src/jaxmg tests examples
python -m mypy
```

The GPU suite distinguishes between `single_gpu` and `multi_gpu` tests. The
multi-GPU tests launch one Python process per GPU. On a workstation with two
GPUs, run the complete smoke suite with:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
JAXMG_GPU_TEST_LAUNCHER=subprocess \
python -m pytest -q -m "gpu and not slow" tests/gpu
```

The two smoke groups can also be selected independently with
`-m "single_gpu and not slow"` or `-m "multi_gpu and not slow"`. Tests
requiring more GPUs than are visible are skipped. On Slurm systems, the test
helper can use `srun` across the current allocation.

### Full test suite

To include the longer validation sweeps, enable the comprehensive tests and
omit the `not slow` filter:

```bash
JAXMG_RUN_COMPREHENSIVE_GPU_TESTS=1 \
JAXMG_GPU_TEST_LAUNCHER=subprocess \
python -m pytest -q tests
```

The largest cases require eight GPUs. Cases requiring unavailable GPUs are
skipped, so a successful run on fewer devices does not cover every process
grid. Within a Slurm allocation, use `JAXMG_GPU_TEST_LAUNCHER=srun` instead.
The existing Jenkins smoke suite excludes the slow sweeps.

The test launcher accepts the following environment variables:

| Variable | Meaning |
|---|---|
| `JAXMG_RUN_COMPREHENSIVE_GPU_TESTS` | Set to `1` to enable the comprehensive sweeps; unset by default. |
| `JAXMG_GPU_TEST_LAUNCHER` | `subprocess` for local GPUs or `srun` for a Slurm allocation. Defaults to `srun` when `SLURM_JOB_ID` is set, otherwise `subprocess`. |
| `JAXMG_GPU_TEST_TIMEOUT` | Timeout in seconds for each launched test case; defaults to `300`. |
| `JAXMG_GPU_TEST_GPUS_PER_NODE` | Override the GPU count inferred from Slurm or the local devices. |
| `JAXMG_GPU_TEST_SRUN_MAX_NODES` | Override the number of available Slurm nodes. `JAXMG_GPU_TEST_SRUN_NODES` is also accepted when this is unset. |
| `JAXMG_GPU_TEST_SRUN_GPU_ARGS` | Additional GPU-binding arguments for `srun`, for example `--gpus-per-task=1`. |

## Open a pull request

Push your branch and
[open a pull request](https://github.com/flatironinstitute/jaxmg/compare):

```bash
git push -u origin my-change
```

In the pull-request description, explain:

- what changed and why;
- any user-visible or compatibility effects;
- which tests were run;
- any hardware-dependent checks that could not be run locally.

Generated build outputs should not be committed.

## Continuous integration

For Python changes, GitHub Actions runs linting and type checking on pushes
and pull requests, independently of the wheel builds.

The release build and GPU tests run on separate systems:

1. **GitHub Actions builds** CUDA 12 and CUDA 13 backends for `x86_64` and
   `aarch64`.
2. **GitHub Actions packages** Python 3.12–3.14 `manylinux_2_28` wheels and
   checks their metadata and native libraries.
3. **Jenkins downloads those wheels** and installs the normal
   `jaxmg[cuda12]` dependency path.
4. **Jenkins tests them** on two physical A100 GPUs using the interface and GPU
   smoke suites.

This ensures that Jenkins tests the wheel produced by GitHub Actions rather
than rebuilding it. AArch64 and CUDA 13 are currently build-validated but are
not runtime-tested by Jenkins.

The implementation is in:

- `.github/workflows/build-wheels.yml`;
- `.github/workflows/ci.yml`;
- `.github/workflows/python-checks.yml`;
- `.github/workflows/jenkins-test.yml`;
- `.github/workflows/jax-compat.yml`;
- `.jenkins/Jenkinsfile`.

## Versioned documentation

The site is published per release with [mike](https://github.com/jimporter/mike)
on the `gh-pages` branch, so documentation for an older release keeps matching
the wheel that shipped it:

| Trigger | Published as |
|---|---|
| Pull request | nothing — `mkdocs build --strict` runs as a check only |
| Push to `main` | `dev`, a mutable build of the development tree |
| Release tag `vX.Y.Z` | `X.Y.Z`, and takes over the `latest` alias |

The bare site URL redirects to whatever `latest` points at, so links in the
README and in `pyproject.toml` should use `/latest/…` rather than a version
number. `0.0.9` is archived because it wrapped the older single-node cuSolverMg
API; do not redeploy it.

Numbered versions are written only by `release.yml`. Never run
`mike deploy X.Y.Z` by hand for a version that has already shipped — that would
silently replace the documentation for a released wheel.

## Release process

This section is for maintainers.

Before a final release, run `.github/workflows/release.yml` manually with a
release candidate such as `1.5.0rc1`. The workflow builds all wheels, runs the
Jenkins GPU tests, and publishes to TestPyPI.

After checking the TestPyPI installation, create the final tag:

```bash
git tag v1.5.0
git push origin v1.5.0
```

The tagged workflow repeats the build and test process, publishes to TestPyPI,
then publishes to PyPI and creates the GitHub release. Manual runs stop at TestPyPI.

Publishing requires the Jenkins secrets, PyPI Trusted Publishers, and
`testpypi` and `pypi` GitHub environments described in
`.github/workflows/release.yml`.

## Versioning

Since `1.5.0`, the native backend uses the public Collectives C FFI. It is
built against the minimum supported `jaxlib` headers and does not link XLA C++
code, so CI tests one compiled wheel against every JAX version in the supported
range. Newer JAX versions still require validation before widening that range.

JAXMg releases are `MAJOR.MINOR.PATCH`. Before `1.5.0`, minor releases tracked
changes to the internal XLA build; the C FFI removes that source-level
dependency.

| Component | Meaning |
|---|---|
| `MAJOR` | Reserved for a major rewrite of JAXMg. |
| `MINOR` | A new backend/API baseline or functionality. |
| `PATCH` | JAXMg fixes, or a widened JAX range, on the same build. |

Compatibility by release:

| JAXMg | JAX |
|---|---|
| `1.0.0` to `1.1.1` | `0.10.1` |
| `1.2.0` | `0.11.0` |
| `1.3.0` | `0.11.1` |
| `1.4.0` to `1.4.2` | `0.11.1`, `0.11.2`, `0.12.0`, `0.12.0.1` |
| `1.5.0` | `0.11.2`, `0.12.0`, `0.12.0.1`, `0.12.1` |
| `1.5.1` | `0.11.2`, `0.12.0`, `0.12.0.1`, `0.12.1`, `0.12.2` |

Each JAXMg release must declare the JAX versions validated against its native
backend in `pyproject.toml`. Keep the minimum FFI header version in
`build-wheels.yml` aligned with the lower bound.

### New JAX releases

A new JAX release does not always need a rebuild: the existing backend may
still work with it. `.github/jax-compat/latest_tested.txt` pins the newest
validated JAX, and Dependabot opens a PR bumping it when JAX releases. That PR
runs `.github/workflows/jax-compat.yml`, which:

1. lists every JAX release between the current `pyproject.toml` range and the
   new pin;
2. takes the latest `ci.yml` wheel built from identical package sources and build inputs, or builds
   one if those artifacts have expired;
3. runs the Jenkins A100 suite once per version, with that exact JAX installed;
4. on success, pushes a commit to the PR that raises the upper bound of every
   `jax` requirement in `pyproject.toml`.

- **Green:** merge the PR. The widened range ships in the next PATCH release;
  add the new JAX to the compatibility tables (README.md, `docs/install.md` and
  above) as part of that release.
- **Red:** investigate the failing API or numerical contract before changing
  the supported range. A rebuild alone need not resolve the failure.

To test a version by hand, run the `JAX compatibility` workflow with
`jax_version` set. Set it to `all` to re-test every JAX the `pyproject.toml`
range admits, for example after changing the native backend.
