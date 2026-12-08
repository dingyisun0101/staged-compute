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

Host-only work creates no CubeCL client and takes no unused backend arena lock.
Pooled scopes acquire that arena and hold it through completion, serializing with
JIT work. Native jobs borrow their captures and cannot detach. All jobs drain
before return or panic propagation. Nested scopes execute inline; recursive
compute execution from a native scope is rejected. The caller participates and
at most the admitted CPU capacity minus one additional workers run jobs.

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
