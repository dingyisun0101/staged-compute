# Execution tutorial

Use `staged_compute` when implementing an independently usable domain library or
primitive. Ordinary mathematics belongs in the separate `staged-math` facade.
All public extension types are selected crate-root exports; internal modules
remain private. Examples use descriptive names and no public backend handles.

## 1. Environment and admission

Choose `ExecutionContext::cpu()` or `ExecutionContext::mixed()` once. Use the
builder when supplying resource leases, GPU identity or payload budgets.
`ComputeEnvironment::inspect()` discovers hardware without launching kernels;
`execution_context.verify()` checks admitted backends with a small real kernel.
Inspection, successful admission and numerical validation are distinct.
The [environment example](../examples/environment.rs) is runnable with
`cargo run --example environment --features cpu` (or `cuda`).

CPU allocation must admit the complete process-visible CPU set. Contexts retain
caller-provided `ResourceLease`s while managed storage remains alive. Budgets
count managed payload, excluding compiler caches, stacks and returned snapshots.
See the [resource contract](CONTRACT.md).

## 2. Inputs and definitions

`Input::owned(value)` retains supplied data. `Input::deferred(loader)` retains a
fallible loader without reading it during declaration or preparation. `Host<T>`
adapts ordinary independent host state; its `Clone` must not alias mutable data.
An input owner defines decoding and validates metadata; compute defines no file
format or numerical cast. `Definition::input(input)` begins a reusable graph.

```rust
use staged_compute::{Definition, ExecutionContext, Host, Input, Result};

fn observe_two_runs(execution_context: &ExecutionContext) -> Result<Vec<f32>> {
    let source = Input::owned(Host::new(vec![1.0_f32, 2.0]));
    let computation = Definition::input(source);
    let prepared_computation = computation.prepare(execution_context)?;
    let first_run = prepared_computation.initialize()?;
    let second_run = prepared_computation.initialize()?;
    assert_eq!(first_run.observe()?, second_run.observe()?);
    first_run.observe()
}
```

Use `then` to append an owner-defined `Operation` and `zip` to compose inputs.
Shared graph dependencies initialize once per launch. The separate
[composition fixture](../tests/consumer/src/composition.rs) demonstrates sharing,
failure propagation and independent initialization through public APIs.

## 3. Fixed preparation and live state

`prepare` validates requirements and constructs an immutable reusable plan.
`prepare_with` supplies explicit `Bindings`; the domain owner defines their
meaning. Preparation fills no numerical values. Each `prepared.initialize()`
creates independent live state. `definition.initialize(context)` combines the
two steps when only one launch is needed. The `initialize_with` variant accepts
explicit bindings. There are no mutable representation/backend setters and no
live-instance `Clone`. Kernel compilation may occur on first dispatch.

## 4. Retained transitions and observations

`definition.with_transition(transition)` attaches an owner-defined resident update.
Its initialized `StatefulInstance` supports `execute`, `observe`, `observe_with`
and completed-step metadata. Failed mutation poisons the instance; no rollback
or automatic CPU replay is promised. Independent launches remain unaffected.
`Observation<Value>` implements a typed, read-only selected measurement. Whole
`observe()` returns an independent host snapshot, never a mutable alias.
Its default `input_buffers(value)` conservatively enumerates all resident buffers.
Override this metadata-only method for a selected measurement to list just every
existing buffer it may access, including cached derived inputs; this avoids
synchronizing unrelated state. Return an error if enumeration fails: compute
propagates it before calling `observe`. Native host allocations need no opaque
buffer descriptors. New callback allocations retain normal scoped completion.

The [retained fixture](../tests/consumer/src/retained.rs) covers completion,
failure and restoration. `PreparedState::restore(input, completed_steps)` restores
independent state under normal admission, without rerunning its original source.
The domain owner validates mathematical checkpoint contents and revisions.

## 5. Implement a primitive

`Operation` and `Transition` validate through `PrepareContext` and return their
respective prepared contracts. `Value` defines independent materialization and
observation. `KernelContext` supplies checked allocation and access, completion,
resource ownership and scoped launch ports. Use `HostAllocation<T>` for native
CPU ownership or `Buffer` for portable byte storage. Cloneable buffer handles
share authority and are not snapshots. Allocation declares payload before filling.

The [arithmetic fixture](../tests/consumer/src/fixture.rs) implements these
contracts. [CPU jobs](CPU-NATIVE-POOL.md) use the existing pool; [mixed mode](GPU.md)
documents profiles, connected placement, replicas, access regions and automatic
transfers. Trusted unsafe launch adapters must declare every read/write region,
uphold ABI/bounds/aliasing invariants, and finish all submitted work before return.
Numerical algorithms and representation policy remain outside compute.

## 6. Orchestration

An application adapter composes Scientific Workflow admission with execution.
Workflow owns experiment dispatch and recording; compute owns a prepared run and
its state. The [domain facade lesson](ERGONOMICS.md) shows this separation.
Workflow is an optional dependency of the consumer fixture only.

See [verification](VERIFICATION.md) for commands, scope and hardware limits.
