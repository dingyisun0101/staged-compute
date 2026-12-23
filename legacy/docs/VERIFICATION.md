# Verification

The repository owns a separate public-API consumer package in `tests/consumer`.
It compiles without access to private execution modules. No test or build
requires the original source checkout or its workspace patches.

## Reproduce

```sh
python3 tools/qualify.py
```

The sequential runner checks formatting, ordinary CPU contracts and doctests,
the runnable domain example, the default definition-only build, strict
all-feature Clippy and rustdoc, and local documentation links. It writes compact
logs and `commands.json` beneath `target/verification` (override with
`STAGED_VERIFICATION_DIR`). It stops at the first failure and changes no baseline.
Development is pinned to Rust 1.100.1. Install Rust 1.97.0 as well for the
explicit minimum-version check (`rustup toolchain install 1.97.0 --profile minimal`).
A C/C++ toolchain and LLVM prerequisites of the pinned CubeCL backend must be
available. CPU JIT tests actually execute native kernels. Historical receipts
retain the compiler and commands originally used; upgrading the development
toolchain does not regenerate them.

## Rust 1.100.1 qualification

On 9 December 2026, all nine qualification commands passed with the development
pin at Rust 1.100.1 and the separate Rust 1.97.0 minimum-version build. CPU tests,
doctests, the example, strict CUDA/all-feature Clippy and rustdoc, dependency
boundaries and documentation links passed under the 30% CPU/RAM cap.

The deprecated atomic `fetch_update` alias now uses its `try_update` implementation
(stable since Rust 1.95), retaining the closures and atomic memory orderings.
Fixed-size byte decoding in the consumer fixture uses slice arrays. Public APIs,
dependency versions and numerical expectations are unchanged. No new performance
or real-device measurements were made. The [compiler receipt](verification/rust-1.100.1.json)
records commands, source hashes and verified resource limits; historical receipts
retain their original compiler.

## Resource limits

On Linux with a user systemd manager and cgroup v2, use:

```sh
python3 tools/limited_run.py --record /tmp/staged-compute-limits.json -- python3 tools/qualify.py
```

This verifies a ceiling of 30% of visible CPU capacity, at most 30% of physical
RAM and at most 8 GiB, fixes affinity and uses one Cargo build job. It refuses an
uncapped fallback. The wrapper is verification tooling, not library runtime
policy. Ordinary applications own their execution-resource admission.

## Scope

CUDA is compiled and linted by the runner. Device execution is separate:
`tests/consumer/tests/gpu.rs` explicitly identifies ignored real-device cases.
The optional Workflow integration fixture is selected with
`cargo test -p staged-consumer --features workflow --test workflow` and runs real
engine/socket/storage exchanges. Neither suite is a performance benchmark or
stress qualification. Historical measurements remain under [origin](ORIGIN.md).

The separately scoped [native/staged coexistence qualification](WORKFLOW.md)
runs a native-only application and a combined dependency graph, including
competing resource owners, cancellation, verified recording and dependency
isolation. Use `tools/qualify_workflow.py` under `tools/limited_run.py`; it does
not join the ordinary CPU unit-test runner.

On 11 December 2026 UTC, all ten commands passed: nine real engine integration
tests, both strict consumer Clippy checks, formatting, active dependency
boundaries and local links. This includes native-only execution, f32/automatic
and f64/isolated combined graphs, cancellation and the six existing CPU Workflow
regressions. Every job ran within the verified 30% CPU/RAM ceiling (nine CPU
equivalents, 8 GiB maximum here). No production runtime API, numerical algorithm,
dependency version or baseline changed. See the
[coexistence receipt](verification/workflow-coexistence.json) for source hashes,
commands, retained initial harness failures and scope limits. CUDA execution and
performance were not measured in this qualification.

## Initial split results

On 8 December 2026: 36 CPU unit/consumer tests, six doctests and the runnable
series example passed. Definition-only isolation, all-feature/CUDA Clippy and
rustdoc, local links and active dependency boundaries passed. The CPU graph
contains one maintained runtime; unused optional registry entries in Cargo.lock
are not active dependency edges. Peak charged memory was 2.44 GiB under the
nine-CPU-equivalent/8 GiB task cap. See the [compact receipt](verification/initial.json).

Workflow and real-device execution were not repeated during this split.

## Registry release preparation

The maintained CPU support package is named `staged-cubecl-cpu` 0.1.0, retaining
its CubeCL 0.11.4 base and original Rust sources. Execution remains 0.1.0.
The release reran all eight qualification commands: 36 CPU tests, six doctests,
the domain example, independent default isolation, strict CUDA/all-feature
Clippy/rustdoc and source/dependency checks passed. The public runtime API and
numerical implementation are unchanged. [Release instructions](RELEASING.md)
state archive inspection, dependency order and registry-consumer requirements.
