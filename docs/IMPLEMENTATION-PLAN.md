# Staged suite implementation plan

Phase 2 translates the [suite architecture](STAGED-SUITE-ARCHITECTURE.md) into implementation and verification work. The decisions below apply to the rewrite. They describe the target layout and the checks needed to qualify it.

## Repository and crate structure

### R01 · Keep three independent repositories

Each library owns its public API, Cargo manifest, documentation, examples, tests and release process. Users can build and consume each layer without checking out a higher layer or a shared parent workspace. Scientific Workflow remains a separate application integration.

| Repository | Public crate | Standalone requirement |
| --- | --- | --- |
| [staged-compute](https://github.com/dingyisun0101/staged-compute) | `staged-compute` | Define and execute a consumer-supplied operation without math, physics or Workflow. |
| [staged-math](https://github.com/dingyisun0101/staged-math) | `staged-math` | Use mathematical operations without physics or Workflow. Deferred execution can depend on compute. |
| [staged-physics](https://github.com/dingyisun0101/staged-physics) | `staged-physics` | Compose a physical law using the lower libraries without Workflow. |

**Check** · Build a fresh external consumer for each crate with only that library declared directly. Resolve lower dependencies from the library's own manifest. Verify that no sibling checkout, local override or higher-layer package is required. Inspect the resolved dependencies as well as the build result.

### R02 · Isolate the rewrite in each repository

Use a separate Git worktree on `codex/refactor` in each existing repository. Each branch has its own history and upstream. Record the exact starting revisions so the three source trees and their historical fixtures can be recovered together. Leave existing working directories and their uncommitted changes in place.

Build the new contracts first. Bring over optimized routines selectively under T10, retaining attribution, source revisions and independent checks. Preserve the legacy releases and their verification evidence. Before promoting a qualified rewrite to a default branch, preserve the legacy revision with a permanent tag.

The committed legacy [physics tree](https://github.com/dingyisun0101/staged-physics/tree/90703681de200e04fce7d039f77a79d0194b061f) pins [math](https://github.com/dingyisun0101/staged-math/tree/bee204c9946d732e0f8b1ce9cdf5b8a8020ad08a), which pins [compute](https://github.com/dingyisun0101/staged-compute/tree/90f6bb99d2b7d3a433ca5fc582f73a9fc490deba). This set of revisions provides a reproducible source reference for evaluating reuse candidates. The rewrite must establish its own correctness and performance evidence.

**Check** · Verify the worktree path, branch, starting revision and upstream for each repository. Check that the original worktrees retain their branches and local changes. Confirm that each new build is independent of the legacy runtime.

### R03 · Expose one public crate per library

Use modules for internal ownership and Cargo features for independently selectable capabilities. Keep implementation details private. Introduce an internal crate only when a concrete technical dependency requires one. Test consumers and integration fixtures stay outside the public API.

Exercise minimal capabilities in isolation. For example, a native scalar math consumer should build without deferred execution, tensors or GPU providers. An application that requests deferred execution should be able to add that capability without taking on higher layers.

**Check** · Build minimal consumers separately from feature-rich consumers and inspect their active dependency graphs. Test supported feature combinations and enforce module dependency directions. Run Workflow integration separately so its dependencies cannot mask a missing standalone dependency or become a prerequisite for the minimal checks.

## Compute interface

The following Rust sketch illustrates the proposed [compute contract](COMPUTE-DESIGN.md). Here `evolution` declares writes to `x` and `y`. The model has already defined `initial_energy` with `.at_initialization()`.

```rust
let mut inputs = Inputs::new();
inputs.bind(&x, initial_x)?;
inputs.bind(&y, initial_y)?;

let program = Program::declare()
    .transition(evolution)
    .retain(&initial_energy);
let plan = program.prepare(&context)?;

let mut first = plan.instantiate(&inputs)?;
let second = plan.instantiate(&inputs)?;
let third = plan.instantiate(inputs)?;

first.execute()?;
let updated = first.observe(&x)?;
let original = second.observe(&x)?;
let baseline = third.observe(&initial_energy)?;
```

### I01 · Assemble inputs independently of preparation

`Inputs::new()` creates a collection keyed by declaration identity. Each `bind` associates a source with its original handle. Callers can assemble the collection before a plan exists. Instantiation resolves the bindings to the selected plan's slots and checks completeness, structure and numerical compatibility. Binding never inserts an implicit cast.

**Check** · Assemble inputs before preparation. Instantiate two compatible plans with different slot orders from the same collection. Verify that both read the intended values. Reject a missing required binding or a mismatched representation before exposing a run.

### I02 · Accept borrowed and owned collections through instantiate

| Call | Ownership and storage |
| --- | --- |
| `plan.instantiate(&inputs)?` | Preserve the collection for further use. Each run owns independent mutable state. |
| `plan.instantiate(inputs)?` | Consume the collection. The planner may reuse compatible storage when ownership, layout and resource constraints permit. |

Neither form leaves a run borrowing the collection. Moving the collection permits allocation reuse without guaranteeing it. Both forms apply the same validation rules.

**Check** · Borrow twice, then move the collection as in the sketch. Advance the first run after the move. Verify that the other runs still have their initial values and that the first run can continue independently.

### I03 · Discover program state from transition writes

During preparation, collect the authoritative targets declared by the attached transitions and follow their read dependencies. An update remains required even when nobody observes its result. Read access alone grants no write authority. Callers need no second registration of the write targets.

`retain` keeps an additional quantity available. The quantity's definition controls when it reads its dependencies. In the sketch, `.at_initialization()` fixes the evaluation time. The prepared plan exposes its resolved state, dependencies and explicit retentions for inspection. Repeated execution uses the resolved slots.

**Check** · Inspect a plan with two coupled write targets, a shared read-only input and a retained initial measurement. Verify that both targets appear as state, the input resolves once and retention grants no write access. Advance the run and check that the retained initial measurement remains unchanged.

### I04 · Return an independent host result from observe

At a completed boundary, `run.observe(&x)?` returns a value that ordinary Rust code can read immediately. Compute completes any necessary transfer before returning. The result remains valid after the run advances or is dropped. Observation preserves the run's authoritative state, step count and stochastic progression.

To process data on the device, declare a derived expression and observe its result. For example, a reduction on a GPU can return a scalar to the host while the input field stays on the device. Include recurring observation and transfer costs in sustained timings.

**Check** · Keep an observation across another step and the end of the run. Verify the original value remains accessible and unchanged. For a device-resident reduction, inspect transfers and verify that observing the scalar requires no readback of the input field.

### I05 · Combine context defaults with local selections

The execution context defines the available resources, mandatory limits and default preferences. A program can refine a default for its workload. An operation can further refine it for that operation. The planner resolves the applicable policies together.

```rust
let context = ExecutionContext::declare()
    .select_device(Automatic);

let program = Program::declare()
    .transition(evolution)
    .select_device(Preferred(Gpu));

let plan = program.prepare(&context)?;
```

Every applicable `Required` constraint and resource limit remains binding. Reject incompatible requirements. Honor a feasible `Preferred` choice before comparing projected cost and report any unmet preference with its reason. Omission and explicit `Automatic` add no local preference. Both preserve applicable defaults and requirements. With no applicable preference, optimize across the admissible choices.

| Available devices | Program policy | Operation policy | Expected outcome for the operation |
| --- | --- | --- | --- |
| CPU | `Preferred(Gpu)` | Omitted | Use CPU and report why GPU was unavailable. |
| CPU | `Required(Gpu)` | `Automatic` | Fail preparation because the grant excludes GPU. |
| CPU and GPU | `Preferred(Gpu)` | `Required(Cpu)` | Use CPU and report why the GPU preference could not be met. |
| CPU and GPU | `Required(Gpu)` | `Required(Cpu)` | Reject the conflicting requirements. |

**Check** · Exercise the cases above with implementations available on both devices. Verify that omission and explicit `Automatic` give the same choices at each scope. Confirm that `select_device(Required(Gpu))` never silently falls back to CPU.

## First standalone compute consumer

Use a separate consumer with only `staged-compute` as a direct dependency. The consumer supplies a transition that adds one to every element of a three-element integer array and a read-only sum. This small case checks the interface before performance qualification.

Bind `[1, 2, 3]` before preparation. Prepare once and create three runs using the two borrows and final move shown above. Observe the first array before advancing it, then execute five steps on that run alone. Verify that the new array is `[6, 7, 8]`, its sum is `21`, and the saved observation and the other two runs still contain `[1, 2, 3]`. Inspect the plan for one discovered write target. Repeat with a GPU preference and a CPU-only grant to check the reported fallback.

## Implementation sequence

1. Exercise the [compute interface](#compute-interface) with the [standalone consumer](#first-standalone-compute-consumer).
2. Establish numerical references and matched native performance baselines under the [performance acceptance rule](STAGED-SUITE-ARCHITECTURE.md#performance-acceptance).
3. Exercise one path through [math](MATH-DESIGN.md) and [physics](PHYSICS-DESIGN.md) using the public interfaces of the lower libraries.
4. Verify standalone builds, numerical correctness and sustained cost before expanding coverage.
