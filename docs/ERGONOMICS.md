# Domain facades and typed observation

The core remains numerical-policy-free. Domain libraries own meaningful types,
representation defaults, scientific clocks, and observations. The separately
compiled arithmetic qualification fixture demonstrates the complete grammar:

```rust
use staged_compute::{ExecutionContext, Result};
use staged_consumer::{SeriesSimulation, SeriesTotal, SeriesValues};

fn example() -> Result<()> {
    let initial_conditions = vec![1.0, 2.0, 3.0];
    let series_simulation = SeriesSimulation::define(initial_conditions)?;
    let execution_context = ExecutionContext::cpu()?;
    let mut running_series_simulation = series_simulation.start(&execution_context)?;
    running_series_simulation.advance_to_iteration(5)?;
    let series_total = running_series_simulation.observe(SeriesTotal)?;
    let final_values = running_series_simulation.observe(SeriesValues)?;
    assert_eq!(series_total, 21.0);
    assert_eq!(final_values, vec![6.0, 7.0, 8.0]);
    Ok(())
}
```

The runnable source is [`tests/consumer/examples/series_simulation.rs`](../tests/consumer/examples/series_simulation.rs).
This is an add-one arithmetic fixture owned by the external consumer package.

`define` validates extent while retaining supplied initial values. `prepare`
selects the owner's f32 default and constructs a reusable executable without
filling backend storage. `start` materializes an independent run. The explicit
`start_with_precision` / `prepare_with_precision` routes choose f64 once; a live
run cannot change representation. Cloning a definition or prepared model never
aliases mutable live state. Backward iteration targets are rejected.

Typed `Observation<Value>` is the expert extension point. It evaluates a read-only
measurement inside checked resource ownership and returns an independent typed
host result. `Instance::observe_with` and `StatefulInstance::observe_with` expose
it without requiring a whole-state snapshot. Failed retained instances reject
these observations too. The domain facade calls it through `observe(SeriesTotal)`.
The total folds in logical order on the backend and reads only one scalar; the
values observation deliberately returns the complete series. No per-element type
lookup, numerical-loop abstraction, worker pool, or transfer API is added to the
ordinary program.

Workflow registers this same model through its backend-independent Simulation
facade. The application bridge retains CPU admission and maps configured stable
names to typed observations. Workflow owns run targets, recording cadence,
completion, failure, cancellation, and durable outputs. Its generic adapter
materializes only due observations. Core compute imports no Workflow types;
Workflow's runtime/client import no staged or CubeCL types.

The runnable fixture is selected with
`cargo run -p staged-consumer --example series_simulation`. It is an example of a
domain facade, not an additional compute API. Mathematical programs use the
separate [staged-math](https://github.com/dingyisun0101/staged-math) facade.

The [execution tutorial](TUTORIAL.md) covers the underlying extension contracts.
The optional Workflow fixture is pinned in `tests/consumer/Cargo.toml`; its
verification is separate from default CPU checks.
