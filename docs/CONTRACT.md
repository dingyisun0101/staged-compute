# Standalone compute contract

This page covers the CPU foundation on `codex/refactor`. The [compute design](COMPUTE-DESIGN.md) gives the broader target. The [legacy contract](../legacy/docs/CONTRACT.md) applies to the excluded reference workspace.

## Declare data and operations

`Field<T>::new(shape)` creates an identity with fixed ordered extents. Two fields with the same type and shape are independent. A scalar has shape `[]` and one element. The consumer supplies the element type, indexing convention, numerical rules and any checks on the relationships between fields.

`Inputs::bind` accepts arrays, slices and vectors with the field's exact element type for rank one. Use `bind_shaped` for explicitly shaped flat data. Shape and length errors, duplicate bindings and unrepresentable sizes fail before execution. Numeric conversion must be explicit in the caller.

Use `Transition::ordered` or `Transition::simultaneous` on mutable declarations to obtain temporary write handles. Each `update` receives the preceding value and a distinct default-filled output. Use `update_with` to declare additional reads. A kernel can read one extra field or a tuple of up to four. For a coupled calculation, use `update_pair_with` on two write handles from the same transition. The kernel sees both prior versions and produces both outputs in one dispatch. The plan enforces both placement policies and exposes the destination slots through `targets()`. An ordinary field or a measurement has no write authority.

- Ordered operations see all preceding writes in the group.
- Simultaneous operations see the same starting values and reject repeated writes to one identity.
- Groups run in program order. Every declared update runs, including those whose outputs are never observed.

A numerical closure must act only on supplied data and immutable parameters. Use independent value types and return errors for failed validation. The host executor cannot roll back external side effects, shared interior mutation or arbitrary hidden closure state. Kernel authors own those restrictions.

## Prepare and instantiate

`Program::prepare(&context)` discovers dependencies, assigns input and version slots, selects the host implementation and records final publications. Preparing the same program again produces an independent plan. Use `slot`, `is_state`, `instructions`, `retained_reads`, `storage_bytes` and `fallbacks` on the plan to inspect the result. Read slots start with the preceding target version. Private output slots follow the input slots in instruction and target order. Each instruction reports its range through `outputs()`.

Context, program and scoped update requests accumulate. `Automatic` adds no constraint. `Preferred(Gpu)` records its unmet preference and reason. `Required(Gpu)` fails because this executor provides only CPU execution. Conflicting requirements fail before a kernel runs. Cross-device cost comparison remains future work.

| Call | Ownership |
| --- | --- |
| `plan.instantiate(&inputs)` | Copy each needed binding into the run. The collection stays usable. |
| `plan.instantiate(inputs)` | Move each needed buffer into the run. Unused bindings are dropped. |

Missing inputs fail with the affected plan slot. Every run owns its mutable state. Plans share immutable instructions and can be used concurrently. The consumer controls concurrency between runs.

`ExecutionContext::memory_limit` bounds the logical bytes of field contents, one private buffer per output and explicitly retained initial results per run. The tightest requested limit applies. This accounting excludes allocator overhead, spare capacity, plan metadata, consumer allocations, returned observations and caller-owned checkpoints. It does not bound process memory.

## Execute, observe and restore

`execute()` and `execute_steps(n)` return after checked completion. A step reads resolved slots and runs kernels on the calling thread. The executor reuses its buffers and clears each private output to the element default before dispatch. This clearing is a recurring cost. Once all kernels succeed, the executor swaps the final versions into the published slots. A returned kernel error names the failing instruction, preserves its cause and reports the completed step count. The run remains usable at that boundary.

`run.observe(&field)` returns an independent host vector. A `Measurement` evaluates on the current values and returns a copyable result. A late live observation can resolve fields already in the plan. Retain a live measurement before preparation to resolve its slots once. Retain the separate handle returned by `at_initialization()` to capture its value during instantiation. Attempting to reconstruct an unretained initial value returns `NotRetained`.

`checkpoint()` copies the published fields, preserves initial observations and records the completed step count. `restore` accepts checkpoints from the same plan or its clones, including another run of that plan. It verifies compatibility before copying into the existing field buffers. A different preparation is rejected. Checkpoints are in-memory values. Stochastic stream state, persistent encoding, device transfers, concurrent kernel scheduling and adaptive control flow remain outside this foundation.

See the [executable example](../src/lib.rs), [consumer](../tests/consumer/src/main.rs) and [acceptance checks](../tests/consumer/src/tests.rs).
