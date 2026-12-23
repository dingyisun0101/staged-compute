# Workflow with native and staged models

Scientific Workflow orchestrates numerical models without depending on staged or
CubeCL. A model implements Workflow's `Simulation` and `RunningSimulation`
contracts beside its independently usable numerical API. The application owns
the adapter; neither execution library imports the other.

## One lifecycle and graph

Both native and staged integrations follow the same lifecycle:

1. `define` validates metadata and retains parameters/recipes, without reading
   scientific inputs, initializing numerical storage or launching workers.
2. Workflow admits resources before `start` initializes the live model. Named
   seeds, verified captured inputs and declared completed dependencies are
   available through `InitializationContext`.
3. `advance` completes one scientific iteration, joining backend work before
   returning. Workflow checks cancellation between these bounded calls.
4. `observe` returns an independent owned result only for a requested observable.
   A staged adapter performs necessary transfers; unsampled iterations do not
   require a full host mirror. Observations do not establish restart checkpoints.

The same study can contain native preparation, staged evolution and native
analysis. All tasks use `simulation`, `run_until` and `record`; scientific
parameters remain in `parameters.json`. Operational policy belongs to
`runtime.json`. Numerical representation and algorithms remain model-owned.

The fixture's scientific arithmetic is deliberately small and exact:
`[0, -2, 7]` receives two native increments, yielding `[2, 0, 9]`; three staged
increments yield `[5, 3, 12]`; native analysis sums to `20`. This is an
orchestration contract fixture, not a physical model or performance comparison.
Both f32 and f64 represent every value in this case exactly.

## Resource and data ownership

| Contract | Numerical owner | Admission |
| --- | --- | --- |
| `WorkflowPool` | Native model running in Workflow's private Rayon pool | Task-private allocation |
| `BackendManagedNativeCpu` | Precompiled CPU backend using its existing pool | Fixed task-local CPU token |
| `BackendManaged` | Full JIT or mixed backend, without a surrounding Workflow pool | Whole-set CPU and optional GPU tokens |

The current development APIs support native-only fixed grants through
`CpuResources::bounded(c)`. An adapter passes its admitted `CpuAllocation(c)`,
retains its lifetime token, and uses that context for initialization, advancement,
observation and any ensemble envelope. `ExecutionContext::cpu_scope` reuses the
same backend pool; member numerics nested under that grant run inline. Native-only
tasks may overlap within study admission. Create one resource grant per admitted
task and clone it for shared users, rather than minting an independent grant for
each member. Neither Workflow nor an adapter creates another numerical pool.

Full CubeCL JIT and mixed CPU/GPU execution still require exclusive ownership of
the entire process-visible CPU set. Task concurrency settings do not override
admission. The existing combined qualification below exercises that whole-set
contract; it is not evidence for the new bounded-native Workflow integration.
Adapters pinned to older Workflow commits require updating to a revision exposing
`BackendManagedNativeCpu` before selecting the bounded-native contract.

The staged adapter retains Workflow's opaque allocation tokens through the final
numerical owner using `ResourceLease`. It records backend environment facts;
native tasks do not fabricate a staged environment. Scientific advancement,
observation, error handling and durable publication retain their existing owners.

Dependency exchange uses `RecordingDependency::artifacts()` and
`StoredStateSeriesReader`, not direct workspace paths. Native and staged fixtures
agree on the application schema `values: Vec<f64>` and consume a producer's final
recorded iteration. This host artifact schema does not change the producer's
internal representation. It is not the staged-math serialization format, and
Workflow does not impose a staged numerical type on native consumers.

## Executable consumers

- [Native-only application](../tests/native-workflow/Cargo.toml): depends on
  Workflow and Serde, with no staged, CubeCL or CUDA dependency. It runs the same
  native preparation and analysis implementations used by the combined fixture.
  The package is excluded from the root workspace so ordinary CPU unit tests do
  not silently become engine integration tests.
- [Combined adapter](../tests/consumer/src/workflow/coexistence.rs): reads verified
  native output at admitted initialization, evolves resident staged state, and
  exposes ordinary named observations.
- [Combined qualification](../tests/consumer/tests/coexistence.rs): runs f32/auto
  and f64/isolated studies. A native task competes with the staged task in one
  phase; process-local lifetime guards reject overlapping numerical owners.
  Downstream native completion also checks that exclusive admission is released.
  Cancellation follows actual staged advancement, retains completed native and
  partial staged records, and prevents downstream analysis. Cancelled recordings
  are rejected by the completed-data reader; their immutable chunks are checked
  separately through verified artifact readers as diagnostic evidence.

Run the separately scoped integration qualification with the resource limiter:

```sh
python3 tools/limited_run.py --record target/verification/workflow-coexistence/limits.json -- python3 tools/qualify_workflow.py
```

Use the repository's existing shared Cargo cache/target when configured. The
runner uses locked offline dependency resolution, one test thread and sequential
commands. It also checks native-only/combined active dependency graphs, strict
Clippy, existing CPU Workflow regressions and local documentation links.
The qualification uses local filesystem storage, the real detached engine and
socket protocol. It does not run CUDA, performance or stress tests.
