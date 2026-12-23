# staged-compute

Declare typed fields and consumer-defined operations. Prepare the program once, instantiate it with independent inputs and observe completed results. The [standalone consumer](tests/consumer/src/main.rs) defines an increment and a sum outside the library.

This refactor branch supports synchronous host execution, optional parallel tiles and explicitly registered resident GPU blocks. Its default build has no third-party dependencies. It is unpublished. The [compute contract](docs/CONTRACT.md) describes the current implementation. The [suite architecture](docs/STAGED-SUITE-ARCHITECTURE.md) and [implementation plan](docs/IMPLEMENTATION-PLAN.md) describe the full target, including mixed execution.

## Try the consumer

Use the pinned Rust 1.100.1 toolchain from this directory.

```sh
cargo run --offline --locked -p staged-consumer
cargo test --offline --locked --workspace
cargo clippy --offline --locked --workspace --all-targets -- -D warnings
cargo doc --offline --locked --no-deps --workspace
python3 tools/check_docs.py
```

The first run advances from `[1, 2, 3]` to `[6, 7, 8]` and reports a sum of `21`. A second run requests a GPU preference and checks the reported CPU fallback. A GPU requirement fails during preparation for this CPU-only consumer.

## Source and verification

- [Consumer checks](tests/consumer/src/tests.rs) exercise the public API. [Internal checks](src/tests.rs) inspect storage reuse.
- [Branch points](docs/IMPLEMENTATION-PLAN.md#repository-and-crate-structure) identify the original revisions of all three libraries.
- The [legacy workspace](legacy/README.md) retains the previous source, fixtures and historical evidence for selective reuse. Cargo excludes it from the active workspace. The new implementation must qualify independently.

CPU and GPU performance, automatic placement across devices and stochastic replay remain unqualified. The [expansion criteria](docs/IMPLEMENTATION-PLAN.md#validation-before-expansion) still apply.
