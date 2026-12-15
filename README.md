# staged-compute

Deferred definitions, resource admission and reusable CPU/CUDA execution.
This crate owns execution mechanics; mathematical domains, representations and
physical laws belong to libraries built above it.

The public API is the crate-root facade. CubeCL is a backend implementation:
ordinary applications use only staged APIs. Definitions retain recipes,
preparation fixes requirements, initialization creates independent live state,
and observation returns independent host values with necessary transfers handled
automatically. A live mutable instance cannot be cloned into an alias.

## Use

Repository development uses Rust 1.100.1, pinned in `rust-toolchain.toml`.
The minimum supported Rust version remains 1.97. Add the crates.io dependency and commit your
application's Cargo.lock:

```toml
[dependencies]
staged-compute = { version = "0.1.0", features = ["cpu"] }
```

The default build is definition-only and brings no device runtime. `cpu` enables
native CPU execution and scoped jobs in the shared CubeCL CPU pool. `cuda` adds
CUDA and mixed placement. The maintained `staged-cubecl-cpu` extension is an internal registry
dependency; consumers need no Cargo patches or sibling checkout.

```rust
use staged_compute::{Definition, ExecutionContext, Host, Input, Result};

fn independent_runs() -> Result<()> {
    let computation = Definition::input(Input::owned(Host::new(vec![1.0_f32, 2.0])));
    let execution_context = ExecutionContext::cpu()?;
    let prepared_computation = computation.prepare(&execution_context)?;
    let first_run = prepared_computation.initialize()?;
    let second_run = prepared_computation.initialize()?;
    assert_eq!(first_run.observe()?, second_run.observe()?);
    Ok(())
}
```

`definition.initialize(&execution_context)` combines preparation and one
initialization. Retain a prepared plan when launching independent runs repeatedly.
Attach `with_transition` for resident updates; only the resulting stateful
instance exposes `execute`. Failure poisons that instance rather than promising
rollback. `observe_with` supports selected typed measurements without whole-state
readback. Representation selection and numerical conversion remain owner policy.

## Guides

- [Execution tutorial](docs/TUTORIAL.md): inputs, binding, independent runs,
  retained updates, observation and extension contracts.
- [Contract](docs/CONTRACT.md): ownership, failure and payload-budget semantics.
- [CPU pool](docs/CPU-NATIVE-POOL.md): native kernels, scoped parallelism and safety.
- [CPU and mixed mode](docs/GPU.md): hardware inspection, placement, coherence,
  CUDA prerequisites and automatic transfers.
- [Domain facade example](docs/ERGONOMICS.md): an independently usable consumer.
- [Workflow integration](docs/WORKFLOW.md): native-only and combined studies,
  resource ownership and verified numerical data exchange.
- [Release procedure](docs/RELEASING.md)
- [Verification](docs/VERIFICATION.md) and [origin](docs/ORIGIN.md): current checks
  and separately retained historical evidence.
- [staged-math](https://github.com/dingyisun0101/staged-math): mathematical objects
  and operations built on this execution layer.

Native-only tasks can instead use `CpuResources::bounded(c)` with a retained
admission lease. `ExecutionContext::cpu_scope` runs borrowed ensemble work in the
same CPU pool; same-grant nested numerical work runs inline, and a one-thread
grant starts no workers. Clones share a grant; independent grants may overlap.
Bounded grants reject CubeCL JIT/raw buffers and GPU execution. See
[native CPU ownership](docs/CPU-NATIVE-POOL.md).

CubeCL JIT and mixed execution require exclusive admission of the whole CPU set visible to the
process. Optional budgets charge managed payloads; they are not hard process-RAM
limits. Scientific Workflow can supply admission through an application-owned
adapter, without a production dependency in either direction.

Run `cargo test --workspace --features cpu` for ordinary CPU contracts.
Optional Workflow and real-GPU suites have separate scopes; see verification.

Licensed under [MIT](LICENSE). Bundled third-party notices are retained by their owning packages.
