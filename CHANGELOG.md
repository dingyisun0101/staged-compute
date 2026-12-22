# Changelog

## 0.2.0

Pin repository development to stable Rust 1.100.1; retain the Rust 1.97 minimum
and check it explicitly during qualification. Replace the deprecated atomic
`fetch_update` alias with `try_update` (stable since Rust 1.95) in byte and job
accounting, preserving the closures and memory orderings.

Admit declared observation inputs and use staged-cubecl-cpu 0.1.1 with its
qualified LLVM bridge. Workflow consumers use the registry release 0.19.0.

## 0.1.0

Initial MIT release of deferred definitions, resource admission, independent and
retained execution, native/shared-pool CPU work and optional CUDA/mixed placement.
CPU jobs use the maintained `staged-cubecl-cpu` 0.1.0 support package, based on
CubeCL CPU 0.11.4. Package preparation preserves the reviewed runtime and API.
