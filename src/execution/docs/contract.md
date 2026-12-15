# Checked scopes and live state

Owns independent roots, target-bound controllers and checked completion across
all physical replicas. Mixed scopes serialize coherent aliases within a context;
CPU arena locking is acquired only for actual CPU backend services. Logical stream
identity survives host-thread changes. Native CPU element loops retain their
existing typed storage and shared pool. Bounded outer entries serialize per shared
grant while independent grants share native backend admission. Full native/JIT/GPU
access acquires exclusive backend admission lazily and holds it through checked
completion. The context's cpu_scope supplies an admitted ensemble envelope without
another pool; same-grant child execution stays inline at effective width one.
Cross-grant/full-backend recursion is rejected before locking. One-thread native
grants start no pool or workers. Failed writes poison exported aliases.
Observations default to CPU; portable resident reductions declare that capability.
Every snapshot is independently owned. Transfer and cache metadata is outside
numerical loops.

See [GPU execution](../../../docs/GPU.md) for capabilities and qualification.
