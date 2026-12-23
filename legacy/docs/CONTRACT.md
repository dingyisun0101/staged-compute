# staged-compute contract

For the planned refactor, see the [staged suite architecture](https://github.com/dingyisun0101/staged-compute/blob/54b461f007e517c407771caa23cdada607ff9d21/docs/STAGED-SUITE-ARCHITECTURE.md).
This page describes the current compute contract.

This engineering component supplies reusable computation descriptions, typed
inputs, one-time binding, independent initialized instances, checked execution
and explicit observation. It introduces no physical model. Numerical fixture
operations are test-owned; mathematical domains and precision rules remain with
their owning libraries.

The implementation owners are definition, input, prepare, execution,
resource, backend, environment and error. Public contracts are deliberate facade reexports;
implementation modules remain private. Use thin module files beside same-named
directories and appropriate local documentation. Internal visibility is private
or narrowly scoped, with pub(crate) as the ceiling.

Construction and planning do not execute numerical operations. Initialization
materializes each shared dependency once per launch. Independent instances share
immutable plans, never mutable buffers. A successful execution establishes
checked completion of all authoritative outputs. Failure does not promise rollback;
failed state cannot masquerade as a completed transition. Observation produces
an independent host value and performs necessary transfers automatically.

CPU execution supports budgeted typed CPU ownership and CubeCL 0.11.4's
process-wide kernel pool, with the approved local scoped-native extension.
Primitive authors may run compiled native CPU kernels on the caller thread or
use `KernelContext::cpu_scope` to submit borrowed Rust jobs to the same pool.
Numerical state uses `HostAllocation<T>`, initialized by
`KernelContext::allocate_host` and accessed through checked `host`/`host_mut`
borrows. Compute supplies no mathematical operation or scalar representation.
Resource admission remains caller-owned. This crate neither schedules experiments nor
creates a second numerical worker pool. Bounded native grants enforce caller-plus-worker capacity in its scoped-native
extension. Raw CubeCL JIT still requires the full process-visible CPU set;
barrier kernels may need more OS workers than CPU capacity. Optional CUDA and mixed execution preserve these CPU ownership rules; see [GPU.md](GPU.md).

A native-only application bridge may declare
`ComputeRequirement::BackendManagedNativeCpu`, pass its fixed `CpuAllocation(c)`
to `CpuResources::bounded(c)`, and retain the token in a `ResourceLease`.
Full JIT/mixed bridges declare `ComputeRequirement::BackendManaged` and use
`CpuResources::exclusive`. These Workflow variants describe the current development
contract; adapters pinned to an older Workflow commit must use its available API. Both
crates remain independent: staged-compute has no Workflow dependency; Workflow has
no staged or CubeCL dependency. Only the integration consumer composes them.
Workflow invokes either backend-managed unit directly, without a surrounding
Workflow numerical pool. Native-only grants reserve the task's fixed capacity;
JIT/mixed grants reserve the whole visible set. Reporting remains truthful through
the last retained token. An ensemble can use `ExecutionContext::cpu_scope` and
execute each member under the same grant, with nested numerical fan-out inline.
Optional GPU admission is described in [GPU.md](GPU.md); math-owned serialization remains outside compute.

A successful `prepare` validates requirements and constructs bound execution
recipes. CubeCL can still compile a kernel on first dispatch; preparation does
not promise an eager LLVM compilation or a warmed cache. Owned input is already
realized host data; deferred input retains a loader and performs no source read
until initialization. File formats, typed decoding and reproducible input capture
belong to the input owner and Workflow, never to compute.

The supported extension is trusted library code. Primitive authors must declare
all authoritative buffers and uphold kernel bounds, representation and aliasing
rules. The scoped unsafe launch callback cannot retain upstream clients/handles
or submit work after returning. Raw launch callbacks must not recursively enter execution.
A raw CPU backend access acquires the shared backend arena and holds it
it through checked completion/drop. While holding it, callbacks must not block
waiting for another thread to enter that arena. Caller-only host operations
do not acquire an unused backend arena or flush an empty device stream.
Pooled native scopes use grant admission without acquiring that arena or creating
a CubeCL client. Bounded outer entries serialize per shared grant; independent
grants use disjoint worker lanes concurrently. Full backend access holds exclusive
admission through completion, excluding bounded native scopes. All borrowed jobs
finish before return or panic propagation; detached jobs are unavailable. Nested
native scopes run inline. A bounded native body/job may enter numerical execution
under its own grant at effective width one. Cross-grant and full-backend recursion
is rejected before admission locks. One-thread grants never initialize the pool.
Scalar specialization, partitioning and grain remain primitive-owned. Native
scope participation is bounded by the admitted process-visible CPU capacity.
The [maintained CPU extension](https://github.com/dingyisun0101/staged-compute/blob/main/vendor/cubecl-cpu/PATCH.md) is an internal registry
dependency. External consumers need no workspace override.
Host<T> requires
independent mutable data under Clone; sharing immutable data is permitted.


Budgets and `resident_bytes()` count buffer payload bytes (at least one byte for
an empty raw allocation) and native CPU payload declared by the owning primitive.
`HostAllocation<T>` is uniquely owned, reserves before initialization, permits
zero-byte payloads, rejects cross-context borrowing and retains admission.
Independent materialization must return independent mutable data; compute cannot
infer the heap footprint of arbitrary `T`. Supplied `Host<T>` inputs remain
caller-owned and uncharged. Allocation metadata is outside payload accounting.
Each physical allocation or retained cache payload is counted once. Budgets exclude
upstream alignment, allocator caches, host observations, JIT memory and stacks.
They cannot establish a hard process-memory or physical-RAM bound.


## Domain grammar and typed observation

The resource-bound public environment is `ExecutionContext`. `Observation<Value>`
evaluates a read-only measurement in its checked KernelContext and returns an owned,
independent host result. Instance and StatefulInstance supply `observe_with`;
whole-value `observe()` remains an explicit snapshot operation. Failed retained
state rejects both routes. Mathematical owners expose meaningful model nouns and
typed `observe(measurement)` calls; scientific clocks and representation defaults
remain outside compute. See [the grammar](ERGONOMICS.md).

`Observation::input_buffers(value)` enumerates existing input buffer descriptors
before the checked scope starts. Its conservative default returns all of the
value's authoritative buffers. A selected measurement can instead return every
buffer it may access, including cached derived inputs, so unrelated buffers are
neither enumerated nor synchronized. Enumeration is metadata-only: descriptor
allocation is allowed, numerical initialization and backend work are not. An
enumeration error propagates before the observation callback runs. Native host
allocations have no opaque buffer descriptors; buffers created inside the
callback remain covered by normal scoped retention and completion.
