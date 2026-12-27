# Standalone compute contract

This page covers the host executor and typed resident block interface in `staged-compute 0.5`. The [compute design](COMPUTE-DESIGN.md) gives the broader target. The [legacy contract](../legacy/docs/CONTRACT.md) applies to the excluded reference workspace.

## Declare data and operations

Inside `specialize!(executor.manifest(), |fields, Real| { ... })`, `fields.real(shape)` creates an identity with fixed ordered extents. Two fields with the same type and shape are independent. A scalar has shape `[]` and one element. The executor supplies the real precision. The consumer supplies the indexing convention, numerical rules and any checks on the relationships between fields.

`Inputs::bind` accepts arrays, slices and vectors with the field's exact element type for rank one. Use `bind_shaped` for explicitly shaped flat data. Shape and length errors, duplicate bindings and unrepresentable sizes fail before execution. Numeric conversion must be explicit in the caller.

Use `manifest.ordered` or `manifest.simultaneous` on mutable declarations to obtain temporary write handles. Each `update` receives the preceding value and a distinct default-filled output. Use `update_with` to declare additional reads. A kernel can read a field, a tuple of up to four fields or recursively paired read sets. Capture a read-only dependency with `field.reader()` without lending write access. A consumer-defined `Target` consumes a single-use `TargetScope` to open one field. It can attach domain or axis metadata to the resulting state while keeping the mutable field private. For a coupled calculation, use `update_pair_with` on two write handles from the same transition. The kernel sees both prior versions and produces both outputs in one dispatch. The plan enforces both placement policies and exposes the destination slots through `targets()`. An ordinary field or a measurement has no write authority.

Use `overwrite_pair_with` when a kernel writes both outputs in full. Scratch contents are unspecified on entry. The borrowed `Partitions` grant splits one output or two aligned outputs at a requested site count inside the plan's worker pool. Each pass joins before the next one starts. Use the global start index for reads and indexed samples. A serial plan calls the kernel on the whole slice. For a pure local map with invariant auxiliary reads, `overwrite_pair_steps_with` can also group a bounded number of steps when the plan has only that operation. A failed group is retried step by step to recover the first failing boundary. On error the earliest failing region wins and both outputs stay private.

- Ordered operations see all preceding writes in the group.
- Simultaneous operations see the same starting values and reject repeated writes to one identity.
- Groups run in program order. Every declared update runs, including those whose outputs are never observed.

A numerical closure must act only on supplied data and immutable parameters. Use independent value types and return errors for failed validation. The host executor cannot roll back external side effects, shared interior mutation or arbitrary hidden closure state. Kernel authors own those restrictions.

## Prepare and instantiate

`Program::prepare(&context)` discovers dependencies, assigns input and version slots, selects an implementation and records final publications. Preparing the same program again produces an independent plan. Use `slot`, `is_state`, `instructions`, `retained_reads`, `storage_bytes` and `fallbacks` on the plan to inspect the result. Read slots start with the preceding target version. Private output slots follow the input slots in instruction and target order. Each instruction reports its range through `outputs()`.

Context, program and scoped requests accumulate. Conflicting requirements fail before execution. Without a GPU grant only the host is available. A GPU requirement must resolve to an admitted device implementation. Preferences take priority over cost, with the most local request controlling a conflict. Inspect unmet preferences through `fallbacks()`. Omission and explicit `Automatic` preserve inherited policies.

### Choosing among explicit alternatives

An operation owner can offer a finite set of complete, semantically permitted programs to `ExecutionContext::prepare_alternatives`. Supply unique keys and comparable recurring cost projections in picoseconds per step. Return `None` for any missing estimate. Only the owner can establish equivalence. The selection contract does not infer interchangeable precision from byte counts, data or hardware. Keep corresponding device requests and local operation labels consistent across alternatives.

A required key excludes every other program before preparation. Admitted plans must meet all mandatory device and storage constraints. A feasible preferred key or device takes precedence over cost. If individually feasible preferences cannot be satisfied together, preparation returns `ConflictingPreferences` without choosing a winner. Otherwise the lowest projected cost wins with declaration order breaking ties. Inspect `Resolution` for the prepared plan, chosen key, unmet preference and per-candidate costs or failures. A preference for a missing key remains visible even when no candidate carried it.

Use `try_prepare_alternatives` when a candidate can fail during declaration. Pass its error under the original key. The planner reports that failure alongside resource and device exclusions and skips the cost estimate for that candidate. Validate shared model constraints before offering alternatives.

Use the winner's typed declaration handles for binding and observation. The plan makes no selection during instantiation or execution. A mismatched binding remains an error. The [alternative tests](../tests/alternatives.rs) use synthetic estimates to check admission, selection and replay. They establish no hardware performance ranking.

### One choice for a declared sweep

Use [`prepare_sweep`](../src/sweep.rs) when a finite set of independent workloads must share one key. Each `SweepCase::new(choices, &context, steps)` has its own grant and a positive expected step count. Count all repetitions at the same cost per step. Supply the same unique keys in the same tie-breaking order for each case. Each entry is a key paired with a `Result<&Program>`. Represent an unavailable specialization with its declaration error.

1. Prepare each allowed alternative under each case's grant. Exclude a key from the whole sweep if it fails anywhere. When none survive, report the first failed case per key. Multi-case failures carry a zero-based case index.
2. Apply preferences among the common keys. Compare device preferences separately in each case. A feasible preference cannot be traded away for a faster total. Conflicting preferences fail before trials.
3. The estimator receives the case index, key and prepared plan. If estimates for competing keys are incomplete in one case, [calibrate](#bounded-calibration-at-setup) every contender in that case using its own context. Cases with complete projections need no trials. Calibration limits apply per case. Include observations and transfers at the expected cadence in each case.
4. Minimize the sum of each case's picoseconds per step multiplied by its expected steps. Use checked integer arithmetic and retain key declaration order for exact ties. Setup contributes zero to this score. Overflow returns `SizeOverflow`.

`SweepResolution` gives the shared key, total recurring picoseconds and prepared case results in input order. The total is absent when a single eligible choice lacks a complete estimate. An assessment can carry a local success without an estimate when another workload excludes its key. Each plan can have its own placement and is reusable independently. No execution step consults the sweep. The [sweep tests](../tests/sweep.rs) compare weighted choices, admission failures, cached trials and exact ties. The score estimates aggregate work across cases. Concurrent dispatch and scheduling remain application responsibilities.

### Bounded calibration at setup

When at least two plans survive requirements and feasible preferences and any of them lacks a comparable estimate, measure **all remaining contenders** on a common basis. This avoids ranking one supplied projection against a different timing protocol. Complete projections win without trials. A unique feasible winner needs no estimate. An excluded plan never runs a trial.

The operation owner attaches a lazy [fixture](../src/calibration.rs) to each alternative. Use `input` for an exposed field and `bind` for owner-validated inputs such as a spring stiffness with private storage. Use a separate representative data set, including a private seed and any stochastic state. Fixtures must agree on the workload revision and number of observations per batch. The owner must ensure equivalent work and observation semantics. The library cannot establish equivalence from field sizes or function labels. Only use self-contained kernels and generators without external effects.

```rust
let fixture = Fixture::new("increment-v1")
    .input(&x, || Ok([10_u32]))
    .observe(&sum);
let first = manifest.program().transition(step).retain(&sum).with_fixture(fixture);
let context = ExecutionContext::declare().with_calibration(
    Calibration::new("cpu-host-v1", 64, 512, Duration::from_secs(2))?
);
let selected = context.prepare_alternatives(
    Automatic, [(1, &first), (2, &second)], |_, _| None,
)?;
```

Each uncached alternative gets a disposable run. In this example one 64-step warmup and three measured 64-step batches use 256 steps per plan. Each batch includes checked completion and the declared observations, including their transfers. The estimate is the median measured batch duration divided by the number of steps. Input generation, instantiation, warmup and teardown count toward setup time only. These short measurements guide selection. They cannot qualify sustained performance.

The total step ceiling includes every warmup. The planner checks this ceiling before generating inputs. The elapsed-time ceiling starts at comparison and is checked between synchronous calls. A call already in progress can exceed the deadline. An expired budget, invalid fixture, failed execution or failed observation aborts the comparison without publishing new readings. Missing fixtures or configuration return `MissingCostEvidence` when ranking is necessary. No unmeasured candidate wins by default.

Inspect `Resolution::calibration` for the environment, workload, batch length, steps executed and elapsed setup time. Each assessment reports a projection, fresh samples, cached samples or no cost when unnecessary. A rejected alternative retains its error. An unchanged context and its clones share the last successful comparison in memory. Reuse requires the same program declaration, fixture identity, provider and grant. A changed program, new pool, new memory or GPU grant, or reattached calibration forces new measurements. Reattach calibration when the host, device, driver, affinity or other external conditions change. Changing the label on an unrelated context cannot import old timings. A concurrent attempt on a busy session returns `CalibrationBusy`.

The [calibration tests](../tests/calibration.rs) verify budget checks, observation cadence, cache isolation, failures and checkpoint continuity. Calibration compares explicit alternatives after provider resolution. Device placement within an individual program still uses the resource grant's projection. The [spring-chain check](https://github.com/dingyisun0101/staged-physics/blob/5fd490fa5a312c4ea380a645364d769332612667/tests/chain.rs) exercises explicit host and CUDA alternatives, with separate trial and production coupling values.

### Execution resources

With the optional `parallel` feature, `cpu_workers(count)` creates a resident Rayon pool shared by plans prepared with that context. A paired `overwrite_pair` implementation receives disjoint output tiles and the complete immutable inputs. It must write every output on success. For a single pure paired instruction the supplied `Tile` bounds the output region and the number of equivalent steps allowed per dispatch. A failed multi-step tile has no published effects. The host retries from the same inputs one step at a time to locate the first failing boundary. A multi-instruction program always preserves single-step ordering. The caller thread waits for completion. General closures still execute once per operation.

An operation owner can offer a complete resident implementation through `Transition::with_device_block` or `Program::with_device_block`. The latter covers all existing transitions in order. Appending another transition discards that offer. A transition-level offer applies only when it covers the whole program. The owner guarantees equivalent numerical rules, publication boundaries and failure checks.

For independently declared transitions use `with_device_stage` with a provider-owned [stage type](../src/schedule.rs). At preparation with a GPU grant, compute presents the complete ordered sequence to `DeviceStage::compose` only when all stages belong to the same family. The provider can recognize compatible operations and compare reader identities before calling `DeviceSchedule::offer`. An unsupported sequence receives no offer. An explicit whole-program block takes precedence. All placement requirements, retained measurements and memory checks still apply. Compilation runs only for a selected block. Stage metadata stays outside the numerical loop.

Declare each field once in `DeviceBindings<B>`. Use `input` for immutable values and `state` for fields written at least once, with a typed callback returning their current contents. Registration checks ordered extents and identity. Attaching the block checks exact coverage and access roles. At preparation, compute resolves field slots, verifies every placement requirement and charges the whole block once. A retained scalar reduction needs its own `ReductionKey<T>` and the same ordered dependencies on both sides. An unsupported observation disqualifies the block.

A selected provider prepares code once. At instantiation and restore, `DeviceInputs::get` accepts only typed keys from that declaration. The provider owns its storage and may retain scalar parameters directly. Each batch makes one `DeviceBlock::advance` call. Observations and checkpoints explicitly request readback and check its length. Immutable inputs keep their original host bindings. The [mixed-field tests](../tests/bindings.rs) exercise distinct integer and real values, reordered fields, multiple reductions, two transitions and repeated writes.

For a retained live scalar, compute supplies a typed result slot for the duration of the read. A successful read needs no heap allocation by compute. The provider controls its own work and transfers. A failed observation returns its error without publishing a value. An initial reduction produces an owned snapshot once at instantiation. Resumption reuses the recorded value. The [binding checks](../tests/bindings.rs) cover a missing optional value, a failed read and a later successful observation.

`grant_gpu(projection)` enables eligible implementations. Compare the projected cost per step for the whole block using item count times each device's rate plus its fixed cost. Supply calibrated rates for the granted resources and amortize recurring observation, synchronization and transfer costs at the intended cadence. CPU wins a tie. Inspect `projected_costs()`, `provider()` and the device of each instruction. The provider prepares code once per plan. Runs own their own buffers. Device allocation errors at instantiation are returned to the caller.

### Planner-managed CPU execution

With the `parallel` feature, a transition can offer serial and partitioned execution through `with_cpu_workload(name, items)`. Both paths preserve fields, scratch requirements, ordering and publication boundaries. The application grants resources when it declares the context. The operation owner supplies comparable whole-step costs for the environment and observation schedule.

```rust
let points = |small, large| [
    CpuCostPoint { items: 100, serial_step_ps: 100, parallel_step_ps: small },
    CpuCostPoint { items: 900, serial_step_ps: 900, parallel_step_ps: large },
];
let two = CpuProfile::new("solver", 2.try_into()?, points(80, 500))?;
let four = CpuProfile::new("solver", 4.try_into()?, points(130, 300))?;
let context = ExecutionContext::declare().grant_cpu_profiles(4.try_into()?, [two, four])?;
let plan = program.prepare(&context)?;
```

The illustrative costs are in picoseconds. At 100 items, two workers cost 80 against 100 for the caller and 130 for four workers. At 900 items, four workers win. Lowering the ceiling to three leaves the caller and two workers eligible. A ceiling of one retains only the serial estimate. The planner never interpolates across worker counts.

| Grant | CPU alternatives |
| --- | --- |
| `cpu_workers(count)` | Use the fixed count. One means the caller alone. |
| `grant_cpu_profile(profile)` | Rank the caller and one profiled count. |
| `grant_cpu_profiles(ceiling, profiles)` | Rank the caller and each profiled count within the ceiling. |

The latest CPU grant replaces the previous one and invalidates setup calibration. Each [profile](../src/profile.rs) needs at least two workers and two strictly increasing item counts. Supply at least one profile. The worker counts must be distinct and all supplied profiles must agree on the workload name, item counts and serial measurements. Invalid sets return `InvalidCostProfile` before provisioning. The common grid gives every covered size a single serial estimate. Profiles may arrive in any order.

**Preparation** · Interpolate each eligible profile over item count with the device rounding rule. Rank by recurring cost, breaking ties in favor of fewer workers. `Required(Cpu)` and feasible CPU preferences allow every eligible count. For Automatic, the best CPU cost replaces the device grant's CPU term. Charge mixed exchange once. An equal device cost favors CPU. Device requirements, preferences and memory admission still apply.

The estimates cover one tagged transition. Untagged programs stay serial under profiled grants. A workload mismatch, an uncovered size or additional transitions beside a tagged one leave the CPU estimate unresolved. If placement needs the comparison, preparation returns `MissingCostEvidence`. A required resident block may run independently.

**Execution** · Context clones and their plans share one pool, sized to the largest eligible count. A serial-only grant creates no pool. A narrower plan groups adjacent regions into at most its chosen number of concurrent jobs. Within each job the kernel sees the original regions in order. Each pass joins before publication. The earliest failing region in logical order supplies the error. Use `Partitions::workers()` for the selected concurrency, `is_parallel()` to branch and `try_for_each` to propagate domain errors. A small input can use fewer workers. The ceiling covers managed workers. Separate contexts with new grants, calling threads and user-created parallelism have separate resource costs. Calibrate each width under the intended shared pool configuration.

**Inspection** · `Plan::cpu_estimates()` lists eligible CPU estimates in ranking order even when the accelerator wins. `projected_cpu_costs()` returns the serial and best pooled costs when both exist. `projected_costs()` gives the CPU and resident totals when compared. `provider()` and `cpu_workers()` report the actual placement. Resident plans report no CPU executor count. See the [worker ceiling tests](../tests/worker_ceiling.rs) and [joint selection tests](../tests/mixed.rs).

### Device cost profiles

Use [`CostProfile`](../src/profile.rs) when one rate and fixed cost cannot represent the whole range. The existing `grant_gpu(Projection)` and `grant_gpu_profile(CostProfile)` each replace the previous GPU grant and invalidate cached setup trials. Both preserve device policies, memory limits and the separate transfer prices.

```rust
let profile = CostProfile::new(Gpu, "solver", [
    CostPoint { items: 100, cpu_step_ps: 1_000, gpu_step_ps: 1_800 },
    CostPoint { items: 400, cpu_step_ps: 4_000, gpu_step_ps: 2_100 },
])?;
let context = ExecutionContext::declare().grant_gpu_profile(profile);
let plan = program.prepare(&context)?;
```

Each point supplies **total picoseconds for one recurring step** under the intended inputs, observation cadence, hardware, worker grant and build. Include the host solver for a mixed implementation. Exclude one-time setup and the mixed exchange priced by `TransferCost`. Use the same work unit as `Manifest::device`. For example, a particle provider that declares $n^2$ items needs the square of its particle count. The owner is responsible for matching the environment and workload to the measurements.

Require at least two strictly increasing item counts, a nonempty provider name and the device class `Gpu` or `Mixed`. Invalid declarations return `InvalidCostProfile`. At preparation a binary search finds the exact point or its two neighbors. Linearly interpolate each cost in item count with integer arithmetic, rounding to the nearest picosecond with halves upward. Costs may decrease. Apply mixed exchange prices once after interpolation. At 200 items the example yields 2,000 ps for CPU and 1,900 ps for the GPU. Equal totals favor CPU. The profile is immutable and shared across context clones. Stepping uses the prepared choice without further lookup or calibration.

For a different provider name or class or a count outside the measured range there is no estimate. If two admissible choices still need ranking, preparation returns `MissingCostEvidence`. If policy or memory already determines the choice, preparation can continue and `projected_costs()` returns `None` when no comparison is available. A profile never launches trial runs. The [placement tests](../tests/mixed.rs) cover these cases and mixed transfer accounting.

### Mixed placement

A [resident block](../src/provider.rs) that performs numerical work on both processors declares `with_host_exchange(HostExchange { download_bytes, upload_bytes, synchronizations })`. Declare per-step upper bounds for variable traffic. Include device data, host scratch and transfer buffers in the block's storage grant. Compute records `Mixed` on every instruction of this indivisible block. Plain GPU orchestration and observation readback remain GPU execution. A numerical decision on the CPU, such as maximum-cardinality matching between GPU steps, requires mixed placement.

Supply a GPU grant and `with_transfer_cost(TransferCost { download_ps, upload_ps, sync_ns })` for mixed execution. The ordinary GPU projection terms for this block include both processors' work and scheduled observations. Add the two byte counts times their respective picoseconds per byte and the number of waits times `1000 * sync_ns` exactly once. Without transfer estimates a mixed block is ineligible. The plan reports the chosen block's `host_exchange()` and both complete step estimates in `projected_costs()` when compared.

`Automatic` compares a feasible resident offer against the host, favoring the host on a tie. A program can currently offer one resident implementation. `Required(Cpu)`, `Required(Gpu)` and `Required(Mixed)` each admit only their own class, including at operation scope. An unmet preference is visible in `fallbacks()`. The [placement tests](../tests/mixed.rs) use synthetic estimates. Neither a low transfer price nor a failed pure GPU request authorizes a change in model semantics.

A failed mixed batch invalidates its private state exactly like a GPU batch. A checkpoint records the actual block class (`M` for mixed) and provider. Restoration rebuilds private state from the logical fields. Moving across placements requires the same explicit bitwise migration checks as other provider changes.

| Call | Ownership |
| --- | --- |
| `plan.instantiate(&inputs)` | Copy each needed binding into the run. The collection stays usable. |
| `plan.instantiate(inputs)` | Move each needed buffer into the run. Unused bindings are dropped. |

Missing inputs fail with the affected plan slot. Every run owns its mutable state. Plans share immutable instructions and can be used concurrently. The consumer controls concurrency between runs.

`ExecutionContext::memory_limit` bounds the logical bytes of field contents, private buffers that must coexist on the selected execution path, host workspaces or provider-declared device storage and explicitly retained initial results per run. The tightest requested limit applies. This accounting excludes worker stacks and call-local scratch, allocator overhead, spare capacity, plan metadata, consumer allocations, returned observations and caller-owned checkpoints. It does not bound process memory.

The planner computes the last reader of each private version after resolving ordered and simultaneous dependencies. It reuses a flat allocation only for the same Rust element type and count, starting with the instruction after that last reader. Published state and pending final outputs remain protected. Inspect the ordered pairs of old and new logical slots with `plan.workspace_reuse()`. Only ownership of an allocation moves. Neither its contents nor its earlier mathematical identity become an implicit argument. A failed host step restores the workspace arrangement before it returns.

A resident block pays for host bindings, retained snapshots and its declared device buffers. The host executor's private outputs are excluded on that path. Each candidate must fit independently. The [lifetime checks](../tests/lifetimes.rs) exercise delayed reads and rollback. The [placement checks](../tests/placement.rs) cover admission and fallback at the exact memory limit.

### Per-run host workspaces

Use [Workspace](../src/workspace.rs) for reusable private storage in a host operation. Supply the maximum simultaneous numerical bytes and a fallible factory for a fresh value. The plan holds the factory. Each host run owns one value per declared operation. The value can be any `Send` Rust type with no borrowed inputs. The factory and kernel can be called concurrently for separate runs. The mutable workspace stays local to its run.

```rust
use staged_compute::{ExecutionContext, Field, Inputs, Program, Transition, Workspace};

let manifest = staged_compute::Precision::Double.prepare(|m|m);
let mut x = manifest.field(staged_compute::Label, [2])?;
let work = Workspace::new(size_of::<[i32; 2]>(), || Ok([0_i32; 2]));
let step = manifest.ordered(&mut x, |mut x| {
    x.update_with_workspace("reverse and add", (), work, |old, (), out, tmp| {
        tmp.copy_from_slice(old);
        tmp.reverse();
        for (dst, &src) in out.iter_mut().zip(tmp.iter()) {
            *dst = src.checked_add(1).ok_or(staged_compute::Error::Kernel("overflow"))?;
        }
        Ok(())
    })
})?;
let plan = manifest.program().transition(step)
    .prepare(&ExecutionContext::declare().memory_limit(24))?;
let mut inputs = Inputs::new();
inputs.bind(&x, [3, 5])?;
let mut run = plan.instantiate(inputs)?;
run.execute_steps(2)?;
assert_eq!(run.observe(&x)?, [5, 7]);
```

The example charges eight bytes each for the field, output and workspace. For two targets use `overwrite_pair_with_workspace`. Its last two arguments are the partition interface and the mutable workspace. Write both outputs completely. A single-target `update_with_workspace` receives a default-filled output.

Use `first.zip(second)?` to combine independently declared workspaces for one operation. This checks the sum before either factory runs. The kernel receives the pair by mutable reference. An initializer failure drops any earlier value from that pair.

**Admission** · Inspect the local budget with `Instruction::host_workspace_bytes()`. Every opaque `Workspace::new` value lives for the entire run. Charge all such values, fields, live output storage and retained results in full. Add the [managed table budget](#sharing-host-tables-under-memory-pressure) before selecting a provider. Use `Plan::storage_bytes()` for the resulting reservation. A resident plan skips those host factories and charges its own declared storage. If a host factory fails, initialization drops already created workspaces and returns the error. The plan stays reusable.

**Ownership** · Compute cannot inspect the contents or allocation behavior of an opaque Rust value. As for device blocks, the operation owner must include all numerical storage and enforce any capacity limits. Use checked size arithmetic, reserve buffers at setup and reject requests beyond the declared bounds before growing storage. Use a [bounded pool](#variable-host-tables) for variable occupancy within that budget.

**Recovery** · Initialize scratch before reading it on every call. Never rely on old contents after a successful step, failure or restore. A retry can see partially written scratch. An in-place restore retains the allocation. A checkpoint contains no workspace data. Creating a new run from a checkpoint invokes the factories again. Use fields for information that affects future results. The [workspace checks](../tests/workspace.rs) cover admission, factory failures, independent runs, restart, host retries and resident placement.

### Fixed host tables

Use `FixedTable::<T>::workspace(entries)?` when the maximum row count is known at declaration. Pass it directly to a workspace operation or combine it with other declarations using `zip`. The [Rust example](../src/fixed.rs) reverses a field using two rows. A row needs `Copy + Send + 'static` and can be a model-specific record without a default value.

Declaration checks the array layout. Each host run allocates the admitted buffers at instantiation, including a new run from a checkpoint. Each call starts empty, including on retry. Append with `push(value)?` or initialize the unused tail with `fill_remaining(value)`. Borrow the occupied slice through `&rows` or `&mut rows`. A push at `capacity()` returns `LengthMismatch`. The table never allocates during execution.

Under memory pressure, sequential operations can use the same buffer only for the same Rust row type and capacity. The run exchanges buffer handles without copying rows. Tables zipped into one operation always have distinct storage for their live rows. The [fixed table checks](../tests/fixed_tables.rs) compare addresses, exercise failed calls and restore, and verify placement and combined budgets.

### Variable host tables

A [scratch pool](../src/scratch.rs) shares one reservation among tables used by the same operation. It composes with other workspaces using `zip`. Declare a byte bound at setup. Ask for typed tables when the number of rows becomes known. This lets a sparse algorithm reserve for the largest possible mix of live rows even when individual tables reach their maxima at different times.

```rust
use staged_compute::{ExecutionContext, Field, Inputs, Program, ScratchPool, Transition};

let manifest = staged_compute::Precision::Double.prepare(|m|m);
let mut x = manifest.field(staged_compute::Label, [3])?;
let pool = ScratchPool::workspace(3 * size_of::<i32>());
let step = manifest.ordered(&mut x, |mut x| {
    x.update_with_workspace("compact positives", (), pool, |old, (), out, pool| {
        let positive = old.iter().copied().filter(|&v| v > 0);
        let mut rows = pool.table::<i32>(positive.clone().count())?;
        for value in positive {
            rows.push(value)?;
        }
        out[..rows.len()].copy_from_slice(&rows);
        Ok(())
    })
})?;
let plan = manifest.program().transition(step)
    .prepare(&ExecutionContext::declare().memory_limit(36))?;
let mut inputs = Inputs::new();
inputs.bind(&x, [5, -1, 9])?;
let mut run = plan.instantiate(inputs)?;
run.execute_steps(2)?;
assert_eq!(run.observe(&x)?, [5, 9, 0]);
```

The plan charges 12 bytes each for input, private output and the pool. Only two positive rows occupy the table. `pool.usage()` separates the reservation, numerical bytes backing live and cached tables, bytes leased for current capacities and successful nonempty numerical buffer allocations. A table starts empty. Read its occupied slice through `&rows`, its row count with `len()` and its admitted length with `capacity()`. An excess push fails without growing the table. Use `fill_remaining(value)` to initialize any unused rows.

Each run starts with an empty cache. Dropping a table returns the buffer to the backing cache, including on a failed step. The next matching element type and entry count can reuse it without clearing numerical memory or allocating new backing storage. Only newly initialized rows are accessible. Idle buffers can be evicted to serve another layout. A large previous request cannot prevent two smaller live tables from fitting. Changing sizes can trigger new allocations even with the same reservation. An in-place restore keeps cached storage. Restoring into a new run creates an empty pool.

A mandatory `table` request fails with `ScratchLimit` if its capacity and the other live tables exceed the local reservation. Allocation can still fail within the reservation. Use `optional_table` only when an equivalent algorithm can proceed without it. A short reservation or failed allocation yields `None`. Invalid layouts still fail. A kernel must preserve every numerical and reproducibility requirement on either path. A missing table never authorizes truncating the data.

The [host checks](../tests/scratch.rs) inspect pool counters, concurrent types, reuse, eviction, mandatory rejection, optional fallback and rollback. These counters exclude allocator overhead, table metadata, spare capacity and allocations outside the pool. Resident providers account for device storage independently.

### Sharing host tables under memory pressure

Preparation keeps all tables private when they fit. If an explicit limit is tighter, compute first shares matching fixed tables, then shares variable caches only if needed. This keeps variable caches warm whenever fixed sharing suffices. Each `ScratchPool::workspace(bytes)` retains its local limit. Host instructions finish in sequence, including all parallel partitions. Runs never share storage.

Let $F$ cover fields, private outputs, retained values and every opaque workspace. Let $D$ be the sum of all fixed table declarations. For each fixed layout, multiply its byte size by the maximum number of simultaneous occurrences in any instruction. Their sum $S$ is the shared fixed cost. Let $P_i$ be the sum of variable pool limits in instruction $i$, including nested `zip` combinations. With no pools, both the sum and peak are zero.

Apply the first matching rule for a limit $L$ before comparing provider costs.

| Grant | Host plan |
| --- | --- |
| No limit or $L \ge F + D + \sum_i P_i$ | Private tables and caches. Reserve $F + D + \sum_i P_i$. |
| $L \ge F + S + \sum_i P_i$ | Share fixed tables and keep private caches. Reserve $F + S + \sum_i P_i$. |
| $L \ge F + S + \max_i P_i$ | Share fixed tables and use a shared cache of $L-F-S$ bytes. Reserve $L$. |
| Smaller grant | Host unavailable. Report the minimum $F + S + \max_i P_i$ when a host plan is required. |

For example, two sequential operations using 64 MiB of managed tables each can share 64 MiB beyond $F$. Two such pools zipped into one operation require the full 128 MiB. Two opaque 64 MiB values also need 128 MiB because both initializers run once and the values coexist. Neither type identity nor matching byte counts allow compute to discard an opaque value.

In `pool.usage()`, `reserved_bytes` and `leased_bytes` describe that pool. The backing cache reports `allocated_bytes` and `allocations`. In shared mode those two counters include other pools in this run. Do not sum them across pools. A matching idle buffer transfers empty. Different layouts can cause repeated evictions and allocations when the cache cannot hold both. The [sharing checks](../tests/shared_scratch.rs) cover this tradeoff, typed reuse, rollback, restore, independent runs and admission against a resident alternative.

## Execute, observe and restore

`execute()` and `execute_steps(n)` return after checked completion. The host runs on the caller or within the granted pool. The executor reuses its buffers and clears each ordinary private output to the element default before dispatch. Total writes skip that recurring cost. Once all kernels succeed, the executor swaps the final versions into the published slots. A returned host kernel error names the failing instruction, preserves its cause and reports the completed step count. The run remains usable at that boundary.

`run.observe(&field)` returns an independent host vector. A `Measurement` evaluates on the current values. Use `manifest.measure` for copyable values or `manifest.array` for an owned vector with a declared length. Retaining an initial array charges the entire payload. Each observation returns an independent copy. On the host, a late live observation can resolve fields already in the plan. Retain a live measurement before preparation to resolve its slots once. Retain the separate handle returned by `at_initialization()` to capture its value during instantiation. Attempting to reconstruct an unretained initial value returns `NotRetained`.

`checkpoint()?` copies the published fields, preserves initial observations and records the completed step count. `restore` accepts checkpoints from the same plan or its clones, including another run of that plan. It verifies compatibility before copying into the existing field buffers. A different preparation is rejected. Checkpoints are in-memory values. A device block reports validated progress at synchronous batch boundaries. On execution failure, `is_valid()` becomes false. Further execution, observation and checkpoint creation fail. Restore drops the old device allocation and reconstructs it from the compatible checkpoint before permitting access. The confirmed count alone does not imply recoverable state. For a different preparation use the portable interface below.

For [indexed randomness](MATH-DESIGN.md#experiment-randomness), supply the seed and logical event coordinates as ordinary bindings or immutable plan parameters. Publish a changing coordinate together with its accepted result. Keep any pending model data needed for continuation in declared fields. Compute has no mutable random generator to capture. An experiment record reconstructs the draw assignment across processes. A checkpoint supplies the accepted state for resuming a simulation.

Use `Measurement::with_operations` and `State::update_chain` to preserve the ordered logical operation names within a single dispatch. Inspect them with `Plan::retained_operations` and `Instruction::operations`. Read slots refer to the actual inputs. Conversion rules and arithmetic belong to the operation owner. The [derived result checks](../tests/derived.rs) cover repeated reads, storage limits and checkpoint isolation.

## Portable checkpoints

Opt in by registering stable names on the [prepared plan](../src/portable/schema.rs). A name identifies the same logical quantity in every process. Declare each state field, read-only binding and retained initial measurement exactly once. Exclude live measurements and private workspace. The order of registration is immaterial.

```rust
let mut schema = plan.checkpoint_schema("walk", 1)?;
schema.field("position", &position)?;
schema.field("next-step", &tick)?;
schema.field("seed", &seed)?;
schema.initial("start", &initial)?;
let bytes = schema.export(&run.checkpoint()?)?;
```

The application or Scientific Workflow stores the bytes. In a later process, declare the program and prepare a fresh plan, then repeat the schema registration with its own handles. Import checks the complete archive before returning a local checkpoint. Use `let mut resumed = schema.import(&bytes)?.into_run()?;` to transfer the saved values into a new run. To restore an existing run of the destination plan use `run.restore(&schema.import(&bytes)?)?;`. Initial measurements keep their original values. Creating a resumed run rebuilds temporary buffers and any resident backend from the restored data.

The model owner supplies the model identifier and revision and must change them for incompatible changes in captured constants, equations, units, event interpretation, numerical environment or any other opaque kernel semantics. Compute cannot inspect Rust closures or establish the equivalence of two machines. Keep the precision and sampling records with the checkpoint. Use trusted checkpoint data from that model.

The [v1 format](../src/portable/format.rs) requires the same provider and device selection, ordered logical operations, named reads and write versions, roles, fixed-width types, shapes and initial measurement dependencies. Changing slot numbers, allocation addresses or declaration order alone cannot change the canonical encoding. Exact UTF-8 names must be nonempty without surrounding whitespace or control characters. Unsupported types, duplicate names, aliases, foreign declarations and incomplete mappings fail explicitly.

The [value codecs](../src/portable/codec.rs) preserve binary32 and binary64 bits, booleans and fixed-width signed and unsigned integers from 8 through 128 bits. Each payload uses little-endian values. Counts and the completed step number use u64. A CRC-32 checks for accidental damage. The destination declaration supplies all allocation sizes. Files, credentials, persistence and archival policy remain with the application. The schema, saved checkpoint and exported bytes are caller-owned. Encoding and validation run only on explicit export and import. Charge any periodic snapshots to the recurring workload.

The [portable checks](../tests/portable.rs) cover rebinding to a different preparation, exact continuation, changed dependency versions, malformed archives and unsupported values. The [provider checks](../tests/placement.rs) also cover restoration into a rebuilt device block and rejection of an incompatible placement.

## Verified migration between providers

Local snapshots and v1 archives keep their original compatibility rules. To permit a provider change, opt in on both preparations with [bitwise migration](../src/portable/migration.rs). The v2 archive carries the actual source provider and device class, the numerical identity and the sampling declaration in addition to the model revision and logical schema. Each plan must use a single device class.

```rust
let source = schema.bitwise_migration("unit-chain-rk4-f64-v1", MigrationSampling::Deterministic)?;
let start = source.export(&fixture.checkpoint()?)?;
fixture.execute()?;
let one = source.export(&fixture.checkpoint()?)?;
fixture.execute_steps(64)?;
let end = source.export(&fixture.checkpoint()?)?;
let saved = source.export(&production.checkpoint()?)?;
```

Use an isolated, representative fixture that exercises the numerical kernels and batch sizes in production. The application can store these reference archives with its qualification evidence. Prepare the destination under its own grant and requirements. The original device need no longer be available.

```rust
let target = destination.bitwise_migration("unit-chain-rk4-f64-v1", MigrationSampling::Deterministic)?;
let verified = target.qualify_from((Cpu, "host"), &start, &[(1, &one), (64, &end)])?;
let mut resumed = verified.import(&saved)?.into_run()?;
```

The destination explicitly names the expected source device class and provider. Every supplied boundary must have a compatible header, exact size, valid checksum and the requested completed count. The caller supplies positive step increments. The library never takes a work request from file contents. Qualification replays the reference on a disposable run. It compares every payload bit at the start and each listed boundary, including all inputs, state fields, counters and initial observations. A mismatch, provider error or missing evidence prevents migration. A successful import restores the saved production boundary. It never publishes reference state.

The returned permission covers one direction, one immutable destination plan, the exact contracts and the reference's read-only input bits. Use new evidence for a changed coupling or bound seed. Ordinary import still requires the original provider. Reverse migration requires its own successful replay. Re-exporting on the destination records its actual provider. Charge qualification to setup and periodic save costs to recurring work.

The numerical identity must cover parameters and numerical conventions opaque to compute. For active indexed randomness use `MigrationSampling::Indexed(&record)` with the model owner's canonical record covering the resolved stream, event mapping, width, bounds and transform versions. The owner checks sampler eligibility and all numerical environment assumptions. Keep the same paired transform even when the consuming simulation moves. Already materialized random inputs with deterministic continuation need no further draws. Compute compares the supplied declarations exactly and cannot validate their scientific meaning.

The [directional tests](../tests/migration.rs) exercise both directions, a delayed numerical difference, altered read-only inputs, incorrect source identity, incompatible sampling and damaged evidence. A finite replay supports the tested boundaries. It cannot establish equality for every trajectory or environment. Live observables and statistical quality need separate evidence. Use trusted reference data and verify its provenance.

See the [executable example](../src/lib.rs), [consumer](../tests/consumer/src/main.rs) and [acceptance checks](../tests/consumer/src/tests.rs).

## External resource lifetime

An execution host can call `ExecutionContext::with_resource_guard` with a
shared, thread-safe owner of its reservation. The context and plans prepared
from it retain that owner. Clones, runs, local checkpoints and portable schemas
retain the same admission through the plan. Attaching another guard preserves
earlier guards. Exported bytes do not retain live objects. Guard lifetime
provides ownership only. The caller must configure matching device and worker
limits and synchronize operations. The executor does not acquire new capacity.

## Shared execution

Use `Executor` and `Evolution` in models shared between standalone and managed hosts. `Program::start` is the one-run path. Placement preferences and requirements support unpriced GPU admission. `Run::execution_report` distinguishes selected devices, provider and confirmed steps. `CheckpointSchema::comparison_key` validates exact state equality across providers without relaxing the restore contract.

The operation owner supplies hardware discovery and resident implementations. Without one, a preferred GPU can fall back with a reason and a required GPU fails preparation. With two feasible choices and automatic placement, an unpriced grant requires calibration or a price. It never implies a speedup.

Inspect placement before execution and read the report after each completed block or failure. Steps are absolute, including any restored prefix. A managed host subtracts the starting count on resume. Counts describe complete numerical steps, independent of launch count.

Compare keys from each provider's own validated v1 archive and schema. The model identity, revision, device classes, operation order, fields and step must match. The key is ephemeral and cannot be used for import. For qualified continuation across providers use the migration contract.

## Named records

A `model!` declaration associates immutable parameters with a `state!` record
inside a real module. `Dynamics::manifest` takes the group's binding and an
observer. It packs the record into one real field in declaration order.
Each host step reads the previous snapshot by value and publishes a complete
successor only on success. The generated packing uses a fixed slice pattern
with no per-step heap allocation. A model must keep its step deterministic.

`Simulation::register` uses the field names joined by hyphens as the
checkpoint key. A renamed or reordered coordinate changes the key. The
schema also verifies the element type. Hosts remain responsible for model
identity, coefficient compatibility and revision selection. This path is
intended for small homogeneous real records. Use domain-specific programs
for grids, integer labels, mixed layouts or resident device evolution.

## Scientific values

Models declare quantities, axes, laws, observation boundaries and update order.
Math establishes numerical meaning and Physics supplies physical roles.
Workflow chooses representation at study preparation. Compute owns layout,
publication, placement and retention. Numerical choices that change the model
or estimator must be explicit in the scientific declaration.

Use `Binding::state` for a native transition on a named record of resolved
quantities. Each step sees an immutable old state and a proposed state initialized
from it. An error discards the proposal. Use independently cloned values without
shared mutable interiors. This host facility is outside recurring device plans
and checkpoint capture. Use a managed program for those capabilities.

Use `Measurement::interpret` to return a mathematical object with the original
axes. Retention charges the original encoded payload. Interpretation occurs on
the observed copy, also for retained initial values.
