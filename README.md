# staged-compute

Declare typed fields and consumer-defined operations. Prepare the program once, instantiate it with independent inputs and observe completed results. The [standalone consumer](tests/consumer/src/main.rs) defines an increment and a sum outside the library.

```toml
[dependencies]
staged-compute = "0.5.3"
```

Use [the value contract](docs/CONTRACT.md#scientific-values) for named heterogeneous states and interpreted observations.

Choose precision once when preparing the simulation. A managed host supplies the
manifest via `Executor`. Standalone hosts can use `ExecutionContext::with_precision`.
The default is binary64. Resolve discrete labels and counters independently of real width.

Declare continuous settings as `Real` in `parameters!`. Call `resolve(fields)` once
inside the specialization to reject overflow, nonfinite inputs and underflow
to zero. Discrete settings retain their values. Library authors can use
`record!` to keep scalar and plane order identical.

For a small state use [named coordinates](src/named.rs). Write the step in a
separate file or in the model module. It sees one immutable snapshot and
returns the complete next state.

```rust
use staged_compute::{real_module, specialize, ExecutionContext, Executor};

real_module! { mod motion {
    staged_compute::model! {
        parameters Rates { dt: Real }
        state Phase { position: Real, velocity: Real }
    }

    fn drift(s: Phase, p: &Rates) -> Phase {
        Phase { position: s.position + p.dt * s.velocity, ..s }
    }

    pub(crate) fn prepare(fields: Fields) -> staged_compute::Result<staged_compute::Simulation<f64>> {
        let initial = Phase { position: 1., velocity: 2. };
        Rates { dt: 0.5 }.initialize(initial).evolve("drift", drift)
            .manifest(fields, |s, _| s.position as f64)
    }
}}

let ctx = ExecutionContext::declare();
let simulation = specialize!(ctx.manifest(), motion, |fields, model| {
    model::prepare(fields)?
});
let mut run = simulation.start(&ctx)?;
run.advance(2)?;
assert_eq!(simulation.sample(run.state())?, 3.);
```

The observation above exports a common reporting type. All coordinates and
updates use the selected precision. Use `try_evolve` for a fallible step.
The [checkpoint test](tests/named.rs) demonstrates layout checks. For
grids and resident device plans, use the domain library's bulk operations.

Use `real_module!` for algorithms that span several functions. A manifest also
owns measurements and device providers. Programs reject mismatched field groups
and conflicting execution settings before allocating run state.

For an existing program, call `program.start(&ExecutionContext::declare().prefer_gpu(), inputs)` and inspect `run.execution_report()`. Use `require_gpu()` to reject a host plan. These choices use the operation owner's registered providers without requiring timing guesses. For measured automatic choice, supply a profile or calibration. The [shared execution interface](docs/CONTRACT.md#shared-execution) lets a solver use either a local context or its host's managed run.

Upgrading from 0.2.0 requires changes to the API and feature selection. See the [release notes](CHANGELOG.md).

The executor supports synchronous host execution, optional parallel tiles and explicitly registered resident GPU blocks. Its default build has no third-party dependencies. The [compute contract](docs/CONTRACT.md) describes the current implementation. The [suite architecture](docs/STAGED-SUITE-ARCHITECTURE.md) and [implementation plan](docs/IMPLEMENTATION-PLAN.md) describe the full target, including mixed execution.

With the parallel feature, a [CPU profile](docs/CONTRACT.md#planner-managed-cpu-execution) lets preparation compare the caller and measured worker counts within a ceiling before choosing between CPU and a resident block. The context shares one pool across plans. The [particle comparison](https://github.com/dingyisun0101/staged-physics/blob/036392e64b6ad9a52a0eef6f2e719e5290bbc35d/docs/W04-WORKER-CEILING-RESULTS.md) passed 160 of 168 timing checks. All eight misses were at 16 particles. A separate [CPU-only comparison](https://github.com/dingyisun0101/staged-physics/blob/689d87ad8d93938e73d833b0de9c553e0b792ddf/docs/W04-ACTUAL-RESULTS.md) measured each width in its intended pool. See the [refactor status](docs/IMPLEMENTATION-PLAN.md#refactor-status) for the scope of the results.

For a workload measured at several sizes, [grant a device cost profile](docs/CONTRACT.md#device-cost-profiles). Preparation interpolates recurring CPU and resident costs at the declared item count.

When estimates for competing plans are incomplete, the owner can supply [representative workloads for bounded setup calibration](docs/CONTRACT.md#bounded-calibration-at-setup). The planner can reuse those measurements across preparations in the same configured context.

For workloads sharing a single numerical choice, [prepare the declared sweep](docs/CONTRACT.md#one-choice-for-a-declared-sweep) before launching any case. The planner checks every grant and minimizes the projected recurring cost over the expected steps.

For host operations that need scratch across calls, [declare a workspace](docs/CONTRACT.md#per-run-host-workspaces). The planner charges the declared bytes and initializes independent storage for each host run. A [fixed table](docs/CONTRACT.md#fixed-host-tables) allocates its full row capacity at instantiation. A [bounded scratch pool](docs/CONTRACT.md#variable-host-tables) can share that reservation among typed tables whose row counts change during execution. When private reservations exceed the memory limit, the planner [shares idle tables](docs/CONTRACT.md#sharing-host-tables-under-memory-pressure) across sequential host operations.

Use a [portable checkpoint](docs/CONTRACT.md#portable-checkpoints) to resume in a newly prepared plan after restart. A versioned schema maps logical names to typed declarations. Local snapshots require no schema. To change providers, [qualify the destination](docs/CONTRACT.md#verified-migration-between-providers) against trusted reference checkpoints before importing production state.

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

The [paired W01 campaign](https://github.com/dingyisun0101/staged-physics/blob/e4699596052a7540ff9286e1036720152db34a80/docs/W01-RESULTS.md) qualified single-thread CPU, four-worker CPU, GPU and automatic placement on the recorded hardware. See the [scope of qualification](docs/IMPLEMENTATION-PLAN.md#backend-and-planner-qualification). The [indexed randomness checks](docs/MATH-DESIGN.md#experiment-randomness) cover stream assignment, observation, checkpoint continuation and CPU/CUDA replay separately.
