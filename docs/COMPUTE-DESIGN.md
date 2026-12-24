# staged-compute design

This document specifies the proposed implementation of the [staged suite architecture](STAGED-SUITE-ARCHITECTURE.md). Decisions C01–C03 define the contract for plan reuse. C04–C06 describe how the planner prepares kernels, instructions and storage. C07–C08 cover backend execution and recovery. The [current compute contract](CONTRACT.md) describes the existing library. The Rust sketch and acceptance checks below describe design targets.

## Reusing a prepared program

Prepare the program once for a fixed structure. Instantiate it with compatible numerical inputs for each run. Use the original declaration handle to address a quantity in any run of a program that includes it.

```rust
let plan = program.prepare(&context)?;
let mut first = plan.instantiate(inputs_a)?;
let second = plan.instantiate(inputs_b)?;

first.execute()?;
let updated = first.observe(&x)?;
let initial = second.observe(&x)?;
```

Here `x` names an authoritative quantity included in the program. Advancing the first run leaves the second at its own initial value. The [compute interface](IMPLEMENTATION-PLAN.md#compute-interface) shows how to bind inputs before preparation, reuse or transfer them at instantiation and discover state from transition writes.

### C01 · Bind numerical inputs at instantiation

Preparation resolves dependencies, structure, representation requirements and the permitted execution strategies. Constants embedded in an expression belong to the definition. The planner may use those constants but cannot assume the values that a later run will supply.

If comparable recurring estimates are missing, [bounded calibration](CONTRACT.md#bounded-calibration-at-setup) can exercise representative fixtures in isolated trial runs. Resolve requirements and preferences first. Run trials only to rank remaining alternatives, keep their observations in the measured work and account for calibration as setup. No trial can consume application inputs or advance a production stream. Reuse compatible measurements within the configured environment. Runtime execution performs no calibration.

Instantiation validates the supplied inputs against the prepared requirements and creates independent mutable state. Callers do not need to classify inputs as fixed or variable. A new seed, initial condition or numerical parameter can reuse the plan when it satisfies those requirements.

**Check** · Prepare once and instantiate twice with distinct valid inputs. Verify each initial state and compare each trajectory with its independent reference. Reject an incompatible input without changing the plan or an existing run.

### C02 · Preserve declaration handles

The declaration handle identifies the logical quantity. The run identifies which instance of that quantity to read. Preparation resolves computational dependencies to plan-local indices. The same declaration can occupy different slots in different plans.

Numerical kernels use resolved indices. An explicit observation can look up a handle in the plan, and a prepared observation can reuse a resolved slot. Callers need no second set of handles. Matching dimensions alone cannot establish identity or membership.

**Check** · Use the same declaration in two plans with different slot layouts. Verify that each observation reads the intended quantity. Reject an unrelated handle with identical structure.

### C03 · Fix logical dimensions during preparation

Every logical axis has an exact extent when preparation completes. A change in rank or extent requires a compatible, separately prepared plan. This gives the planner concrete iteration bounds and opportunities for layout and kernel specialization. It also means that studies spanning several sizes can incur several preparation costs.

| Change to a prepared field of shape `[4096, 3]` | Can the plan be reused? |
| --- | --- |
| Different numerical values in the same representation | Yes, if they meet the declared constraints. |
| Different active rows within the declared capacity | Yes, if activity is represented as input or evolving state. |
| Different sparse occupancy | Yes, within the storage and resource contracts. |
| Logical shape `[8192, 3]` or `[3, 4096]` | No. Both change the ordered extents. |

Fixed logical dimensions do not fix the number of stored entries, require a particular device layout or guarantee a constant physical allocation size. All physical representations remain subject to the resource grant.

**Check** · Exercise the changes above. Reject a shape mismatch before numerical execution, even when the total element count matches.

## Preparing execution and storage

### C04 · Let providers declare in-place kernels

A provider may declare an in-place implementation and specify which input and output regions can share storage for each supported representation and layout. The planner alone chooses whether to use it. `ThisObject` can advance an identity using fresh storage. `NewObject` can receive storage from a temporary whose last use is complete.

Before permitting an overwrite, account for every alias, pending reader and retained version. Preserve the kernel's input dependencies and the validation and publication rules for the entire output group. Use separate output storage when an overwrite could expose a partial update or destroy a value still required on failure. Among legal choices, reuse storage when it improves projected workload cost.

**Check** · Compare separate and in-place execution. Delay a reader of the old version through an alias and verify that its input survives. Fail validation of one coupled output and verify that no member of the group is published.

### C05 · Lower the logical graph to executable instructions

The logical tables preserve operation meanings, versions, effects, constraints, dependencies and alternatives. During preparation, the compiler lowers them to compact instructions for kernel calls, transfers, synchronization, selection among prepared alternatives, validation and publication.

Instructions reference the prepared schedule and address storage by slot. Each run binds those slots to its own allocations. Keep a separate mapping from instructions back to declarations for diagnostics, including fused operations. Repeated steps execute the instructions without traversing the logical graph or rediscovering eligible kernels.

For a declared retry, prepare the trial body, acceptance branch and failure exit once. After rejection, the next trial can reuse the workspace once pending accesses finish. The operation owner supplies the acceptance rule. Compute enforces the declared control flow, storage lifetimes and publication boundary. [Adaptive integration](PHYSICS-DESIGN.md) uses this mechanism.

**Check** · Execute the same plan in two runs with distinct storage. Trace a fused instruction to its source operations and verify that repeated steps perform no graph construction or provider search.

### C06 · Plan predictable storage and manage variable demand

During preparation, use lifetimes to plan authoritative state, reusable intermediates and ordinary workspaces. Establish that the grant can support at least one legal strategy, including its required workspace. Account for any variable requirements using declared bounds or explicit admission checks when the demand becomes known. Instantiate the predictable storage once per run.

For a [fixed host workspace](CONTRACT.md#per-run-host-workspaces), use the same declaration of numerical bytes as for a provider's private storage. The operation owns its Rust type and the bound on every internal table. Compute owns admission, initialization and the lifetime of the value. This keeps native algorithms usable independently and lets a run reuse typed storage without passing a lock through every call. Reject demand above the bound before modifying the work tables. A persistent cache that can affect future results belongs in checkpointed state.

Use a managed pool for changes in sparse occupancy, occasional scratch space, optional layouts and device replicas. Track reserved capacity, physical allocations and occupied entries separately. A reservation alone cannot guarantee allocation. The grant covers the resources managed by compute.

[Variable host tables](CONTRACT.md#variable-host-tables) reserve a bound on the live mix of table capacities. Check actual requests against that reservation. Idle typed storage is reusable and evictable. Caches are private to a run and have no checkpoint identity.

**Automatic sharing** · Preserve private storage when the grant permits. Under pressure, [share fixed tables](CONTRACT.md#fixed-host-tables) of identical type and capacity across sequential operations first. Each run allocates them at setup. If needed, [share variable caches](CONTRACT.md#sharing-host-tables-under-memory-pressure) as well. Changing variable layouts can cause repeated eviction and allocation. The admission bound relies on each instruction finishing all partition work before the next instruction starts. Revisit the bound before overlapping instructions. Opaque workspace values remain private and device replicas have separate budgets.

For example, with a 4 GiB grant and 2.5 GiB already committed, an optional 2 GiB replica would bring simultaneous demand to 4.5 GiB. Skip the replica and use a prepared legal alternative. If no strategy can meet mandatory demand, report the resource failure. Every fallback must still honor all requirements.

**Check** · Exercise both optional and mandatory demand above the grant. After warm-up, count numerical allocations across repeated steps with stable demand. The target is zero recurring allocations. Measure growth separately when demand changes.

## Executing and recovering a run

### C07 · Allow reusable backend execution blocks

A backend can support both individual kernel calls and reusable blocks of compatible instructions. Compute chooses the dispatch granularity during preparation. Compare the block's setup cost and expected reuse with the recurring costs of dispatch, synchronization and any lost opportunities to overlap work.

Compute retains control of the global schedule, dependencies, resource grant and checked completion. A block declares its inputs, outputs and storage requirements and reports completion or failure. Its internal schedule must preserve every required ordering, validation, publication and observation boundary. Split the block or dispatch individual kernels wherever the backend cannot honor those rules. The caller uses the same `execute()` and `execute_steps(n)` interface in either case.

**Check** · Compare individual dispatch and a prepared block for the same operations. Verify equivalent values, ordering and failure behavior, including a delayed reader and a failure inside the block. Count preparation and dispatch separately across repeated steps.

### C08 · Recover from explicit checkpoints

Ordinary execution requires no per-step snapshot. On failure, report the cause, the last confirmed completed step and whether the run remains usable. For a backend block, count only steps whose completion and validation can be confirmed. That progress record does not guarantee the corresponding state is still available. If a partial write or outstanding backend work leaves state integrity uncertain, invalidate the run. Reject further execution, observation and checkpoint creation until successful restoration or replacement.

At a valid completed boundary, the caller can capture an independent checkpoint. Compute captures and validates the authoritative values, completed step count, logical event coordinates and other state required for continuation. Indexed draws have no cursor to save. Preserve any pending noise required by the method with its accepted state. Math and physics declare the numerical and physical state their algorithms require. Scientific Workflow chooses checkpoint timing, persistence and recovery policy.

Use plan identity for ordinary local snapshots. For restart, a [portable schema](CONTRACT.md#portable-checkpoints) explicitly binds model revision and stable logical names to fields and retained initial observations. Reconstruct a local checkpoint only after verifying the complete archive against the new preparation. Restart preserves initial observations without reevaluating them. The v1 contract rejects provider and device changes. An explicit [v2 migration](CONTRACT.md#verified-migration-between-providers) can qualify a different provider for the same numerical and stochastic contract by replaying reference checkpoints on a private destination run. The result applies only in the verified direction and for the same fixed inputs.

Restore only compatible checkpoints. Ensure that outstanding work from the failed execution cannot modify restored storage. Publish the restored state only after validation succeeds. Resume from the saved boundary, including its stochastic coordinates. A failed restore cannot make an invalid run usable.

**Check** · Save a checkpoint after step 6,000. Confirm step 6,326, then inject a partial write during step 6,327 that leaves state uncertain. Verify the reported progress and invalidation. Reject an incompatible checkpoint. Restore the saved checkpoint, execute 4,000 steps and compare the result and stochastic progression at step 10,000 with an uninterrupted reference.
