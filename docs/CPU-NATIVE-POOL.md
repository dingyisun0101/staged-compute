# Native CPU execution and the shared pool

Primitive owners choose native caller execution or `KernelContext::cpu_scope`
for precompiled Rust jobs. Both preserve fixed representation and resource
admission. The scope submits borrowed jobs to the existing CubeCL dispatcher;
there is no second worker pool. Mathematical grain, partitioning, reduction order
and numerical algorithms belong to the primitive author.

`KernelContext::allocate_host` reserves payload before initialization and returns
uniquely owned `HostAllocation<T>`. Checked `host` and `host_mut` borrows reject
foreign contexts. Allocation failure releases its reservation; ownership retains
the admission lease through the last live allocation. Arbitrary native values
remain CPU-only rather than being copied to a GPU as opaque Rust structures.

`CpuResources::bounded(c)` accepts a fixed native-only grant, where
`1 <= c <= available_parallelism()`. Cloning resources or their context shares one
grant identity: outer calls serialize within that grant. Independently admitted
grants may overlap, using disjoint lanes in the existing pool. Each native scope
has at most `c - 1` worker participants plus its caller. A one-thread grant runs
on the caller without initializing the pool. Worker creation is lazy; previously
created workers remain reusable. Admission is a CPU-capacity contract, not an OS
thread-count or hard affinity guarantee. The external authority must account for
the complete task grant, including caller-only numerical work.
Grants and the initialized backend assume a fixed process-visible CPU set; they
do not dynamically resize when process affinity or CPU quotas change.

`ExecutionContext::cpu_scope` supplies the same borrowed `CpuScope` grammar to an
application-owned ensemble. A bounded envelope's jobs may initialize, execute or
observe numerical instances using that same grant. Nested native scopes execute
inline with effective capacity one, preventing nested fan-out. Cross-grant or
full-backend execution from a native body/job is rejected before waiting on any
grant. Joining a detached thread that tries to reenter the held grant is outside
this scoped grammar and can deadlock; use `spawn` on the supplied scope.

Bounded grants reject raw CubeCL buffers, JIT launches and mixed/GPU execution
before runtime initialization. `cpu()` / `CpuResources::exclusive` retain full
CPU/JIT capability and require whole-visible-set admission; mixed mode retains
that requirement. Full backend access excludes bounded native scopes through
checked completion. Native jobs take neither the raw CubeCL arena nor a global
caller lock. Independent full-context host-only work retains its existing overlap
without an unused arena/client. Native jobs cannot detach: all submitted jobs and
borrowed captures drain before return or panic propagation. The first worker
panic propagates after draining; a body panic takes precedence.

The [maintained backend extension](https://github.com/dingyisun0101/staged-compute/blob/main/vendor/cubecl-cpu/PATCH.md) records the exact
upstream source, licenses, dispatcher changes and lifetime-erasure invariant.
It is published as the optional `staged-cubecl-cpu` registry dependency.
Repository development uses its versioned path; registry consumers receive the
same maintained implementation automatically. The upstream CubeCL CPU facade feature is
not enabled: all CPU work uses this single maintained runtime and pool.

The [public consumer tests](../tests/consumer/src/resources/native_pool.rs)
exercise borrowed jobs, nesting, panic draining, capacity and JIT coexistence.
This repository does not claim zero dispatch overhead or universal native-speed
performance. Historical measurements are identified in [origin](ORIGIN.md).
