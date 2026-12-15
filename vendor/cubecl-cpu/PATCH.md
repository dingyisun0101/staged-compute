# Maintained scoped-native CPU extension

Published as `staged-cubecl-cpu`, an internal implementation dependency of staged-compute. Base: the exact crates.io `cubecl-cpu`
0.11.4 archive at upstream revision `d092bd99b1323d58c3c58c042da237b46bb17dfd`.
Archive SHA-256: `a5622ec8466f1b1373c5b0e2e420f30a9b49ad06b1919232daaefb748d77941a`.
Original MIT and Apache-2.0 licenses are retained. This distribution selects the MIT license option; original notices remain.
The standalone manifest identifies this maintained fork; upstream source is preserved. Unused registry metadata, the
workspace-inherited original manifest and vendored lockfile are omitted. The
registry cache is unmodified.

`native::scope` uses the existing dispatcher workers for borrowed precompiled
Rust jobs. No new pool or dependency is added. JIT tasks retain their engine,
keepalive, dependency counter and barrier behavior. Dispatcher queue accounting
increments before publication so a fast worker cannot decrement from zero.

Pending native-job accounting uses `AtomicUsize::try_update`, stable since Rust
1.95. The older `fetch_update` spelling is deprecated on current stable Rust;
its replacement preserves the checked increment and atomic memory orderings.

The only lifetime erasure is private in `native/task.rs`. An invariant scoped
borrow grammar prevents escaping captures; completion tickets outlive closure
captures and the scope body. All tickets drain before returning or propagating
panics. A cleanup guard drains before the borrowed scope is destroyed; an
unexpected failure of that final drain aborts rather than releasing live borrows.
Dropping an unexecuted queue entry runs it synchronously. Nested scopes
run inline. Tagged `native::scope_with_capacity` reserves disjoint lanes for
independent native callers, with at most capacity minus one workers plus the
participating caller. A capacity reservation queues when simultaneous callers
would exceed the process-visible CPU set; it never holds the pool lock while
waiting. Workers start lazily, and capacity one does not initialize the pool.
Cloned grant serialization and native-versus-JIT/GPU admission belong to staged
compute. Its bounded scopes share admission; full backend access takes exclusive
admission through completion. Native work takes neither a global caller lock nor
the raw CubeCL arena. A grant identity is propagated into every borrowed job;
nested scopes inherit that identity and execute inline. Crossing identities is
rejected before dispatch.

Native scopes are CPU-only. Domain types, numerical algorithms and grain policy
remain outside this dependency. The original experimental scheduler variants
are unchanged; the global pool still constructs the dispatcher.

Native handoff spins for at most the existing 200 microsecond idle interval;
JIT retains its yielding policy. Scope completion spins for at most 100
microseconds before using a condition variable. Neither wait is unbounded.

This directory is the explicitly maintained CPU source selected by the optional
direct registry dependency in staged-compute's published manifest. Repository
development uses the same package through its versioned path. No consumer-side Cargo patch is
needed. CubeCL's umbrella `cpu` feature is deliberately disabled; execution uses
`cubecl_cpu::CpuRuntime` directly, preventing a second registry CPU runtime/pool.
The CubeCL facade continues to supply shared kernel APIs and optional CUDA.
Definition-only builds activate none of these CPU dependencies. This extension
is not represented as an API supplied by the published upstream package.

## Qualified LLVM bridge

The CPU backend pins its existing transitive `llvm-sys` bridge to 231.0.3.
`pliron-llvm` 0.19 imports target-initialization wrappers absent from 231.0.6;
a fresh consumer previously failed before compiling the application. The pin
keeps the already qualified bridge and adds no provider, runtime or worker pool.
The complete physics/Workflow consumer is the fresh-root regression.

